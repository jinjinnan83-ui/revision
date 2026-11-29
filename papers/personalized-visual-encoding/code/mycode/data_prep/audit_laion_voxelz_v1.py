#!/usr/bin/env python3
"""Independent audit for the LAION voxel-z v1 responses.

The audit re-reads every source instead of trusting the artifacts it checks:

  * raw ``data/laion/roi_responses/<sub>.npz`` (trial table + labels + sessions);
  * metadata and the holdout manifest;
  * ``scan/split.json`` and every ``*_inputs.npz`` (hashes + trial order);
  * the NC map and ROI masks (current file hashes vs the scan record);
  * every support file and its ``analysis_units`` row;
  * the response NPZ and its manifest, and the run manifest.

Exit codes (contract v2): ``0`` = every hard check passed, ``20`` = at least
one hard check failed.  Soft states (insufficient / unestimable / missing
reliability) are written to JSON only and never change the exit code.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import voxelz_v1_core as core  # noqa: E402
from common import analysis_units, provenance_v2, selector  # noqa: E402

PROJECT = Path(
    os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
)
DEFAULT_OUT = PROJECT / "data" / "laion_voxelz_v1"
RAW_ROOT = PROJECT / "data" / "laion" / "roi_responses"
LAION_ROOT = Path(
    os.environ.get("LAION_ROOT", "/nfs/z1/zhenlab/LAION-fMRI")
)
METADATA = LAION_ROOT / "stimuli" / "task-images_metadata.csv"
HOLDOUT_MANIFEST = PROJECT / "face_candidate_manifest.csv"
RELIABILITY_SEED = 20261119
RELIABILITY_REPEATS = 200
COVERAGE_MIN = core.DEFAULT_COVERAGE_MIN
EXPECTED_SESSIONS = 30
EXPECTED_TRIALS = 31856
PRIMARY_VARIANT = "all_nc20"
EXPECTED_N_VAL = core.EXPECTED_N_VAL
EXPECTED_N_TEST = core.EXPECTED_N_TEST


def log(message: str) -> None:
    print(f"[{message}]", flush=True)


def read_shared(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            str(row["image_name"])
            for row in csv.DictReader(handle)
            if row["unique_or_shared"] == "shared"
        }


def read_holdout(path: Path, subject: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            str(row["image_name"]): str(row.get("category", "unknown"))
            for row in csv.DictReader(handle)
            if row["subject"] == subject
        }


def load_source(subject: str) -> dict:
    path = RAW_ROOT / f"{subject}.npz"
    data = np.load(path, allow_pickle=True)
    return {
        "path": path,
        "sha256": provenance_v2.sha256_file(path),
        "labels": np.asarray(data["image_label"]).astype(str),
        "sessions": np.asarray(data["session"]).astype(str),
        "run": np.asarray(data["run"]).astype(str),
        "beta_index": np.asarray(data["beta_index"]).astype(np.int64),
    }


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_of(labels, shared: set[str]) -> dict:
    return core.split_sampling(labels, shared, n_val=EXPECTED_N_VAL)


def finite_fraction(values: np.ndarray) -> float:
    return float(np.isfinite(values).mean())


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def reliability_rel2(
    responses: np.ndarray,
    labels: np.ndarray,
    split: dict,
    seed: int = RELIABILITY_SEED,
    repeats: int = RELIABILITY_REPEATS,
) -> dict:
    """Split-half reliability of the two-presentation test target.

    For every test image with at least four presentations, draw two disjoint
    two-presentation means (fixed seed, ``repeats`` draws) and correlate them
    across images; report the mean over draws.
    """
    _, _, _, trials_of = core.unique_trials(labels)
    eligible = []
    for image_index in split["test_images"]:
        trials = trials_of[int(image_index)]
        if len(trials) >= 4:
            eligible.append((int(image_index), trials))
    if len(eligible) < 10:
        return {"rel2": float("nan"), "n_images": len(eligible), "repeats": repeats}
    draws = []
    for repeat in range(repeats):
        first, second = [], []
        for image_index, trials in eligible:
            rng = np.random.default_rng(seed + repeat * 100003 + image_index)
            permuted = rng.permutation(trials)
            first.append(responses[permuted[:2]].mean())
            second.append(responses[permuted[2:4]].mean())
        draws.append(pearson(np.asarray(first), np.asarray(second)))
    draws = np.asarray([value for value in draws if np.isfinite(value)])
    return {
        "rel2": float(draws.mean()) if draws.size else float("nan"),
        "rel2_sd": float(draws.std(ddof=0)) if draws.size else float("nan"),
        "n_images": len(eligible),
        "repeats": repeats,
        "seed": seed,
    }


def session_counts(labels, sessions) -> dict[str, int]:
    return {
        str(session): int((sessions == session).sum())
        for session in np.unique(sessions)
    }


def verify_session_files_once(
    subject: str,
    target: str,
    inputs,
    hard: list[str],
    cache: dict,
) -> None:
    """Hash each beta/trials file once per subject, not once per ROI."""
    beta_paths = [str(value) for value in inputs.get("beta_path", [])]
    trials_paths = [str(value) for value in inputs.get("trials_path", [])]
    beta_hashes = [str(value) for value in inputs.get("beta_sha256", [])]
    trials_hashes = [str(value) for value in inputs.get("trials_sha256", [])]
    if (
        len(beta_paths) != EXPECTED_SESSIONS
        or len(trials_paths) != EXPECTED_SESSIONS
        or len(beta_hashes) != EXPECTED_SESSIONS
        or len(trials_hashes) != EXPECTED_SESSIONS
    ):
        hard.append(f"{subject}/{target}: incomplete beta/trials hash manifest")
        return
    signature = (beta_paths, trials_paths, beta_hashes, trials_hashes)
    baseline = cache.get(subject)
    if baseline is not None:
        if signature != baseline:
            hard.append(f"{subject}/{target}: beta/trials records differ across ROIs")
        return
    cache[subject] = signature
    for position, (beta_rel, trials_rel) in enumerate(zip(beta_paths, trials_paths)):
        beta_file = Path(beta_rel)
        trials_file = Path(trials_rel)
        beta_file = beta_file if beta_file.is_absolute() else PROJECT / beta_file
        trials_file = trials_file if trials_file.is_absolute() else PROJECT / trials_file
        if not beta_file.is_file():
            hard.append(f"{subject}/{target}: beta file missing")
            continue
        if provenance_v2.sha256_file(beta_file) != beta_hashes[position]:
            hard.append(f"{subject}/{target}: beta hash changed since scan")
        if not trials_file.is_file():
            hard.append(f"{subject}/{target}: trials file missing")
            continue
        if provenance_v2.sha256_file(trials_file) != trials_hashes[position]:
            hard.append(f"{subject}/{target}: trials hash changed since scan")


def check_target(
    subject: str,
    target: str,
    variant: str,
    finite_mode: str,
    out_root: Path,
    source: dict,
    split: dict,
    holdout: dict[str, str],
    scan: dict,
    response_payload: dict,
    response_manifest: dict,
    units_row: dict,
    manifest: dict,
    hard: list[str],
    soft: dict,
    session_file_cache: dict,
    primary: bool = True,
) -> dict:
    group, roi = selector.split_target(target)
    record: dict = {
        "subject": subject,
        "group": group,
        "roi": roi,
        "target_key": target,
        "variant": variant,
        "status": units_row["analysis_status"],
    }
    labels, sessions = source["labels"], source["sessions"]

    # --- analysis_units / response status -----------------------------------
    npz_roi_index = list(response_payload["roi_names"].astype(str)).index(roi)
    npz_status = str(response_payload["analysis_status"][npz_roi_index])
    record["npz_status"] = npz_status
    if npz_status != units_row["analysis_status"]:
        hard.append(f"{subject}/{target}: npz status {npz_status} != units {units_row['analysis_status']}")
    if str(response_payload["manifest_sha256"]) != manifest["manifest_sha256"]:
        hard.append(f"{subject}/{target}: response NPZ manifest mismatch")

    # --- support chain ------------------------------------------------------
    support_path = out_root / "support" / subject / group / roi / f"{variant}.npz"
    if not support_path.is_file():
        hard.append(f"{subject}/{target}: support file missing")
        return record
    support = np.load(support_path, allow_pickle=True)
    inputs = np.load(
        (PROJECT / scan["inputs"][target]["path"])
        if not Path(scan["inputs"][target]["path"]).is_absolute()
        else Path(scan["inputs"][target]["path"]),
        allow_pickle=True,
    )
    checks = {
        "subject": (str(support["subject"]), subject),
        "target": (str(support["target_key"]), target),
        "variant": (str(support["variant"]), variant),
        "group": (str(support["group"]), group),
        "roi": (str(support["roi"]), roi),
        "nc": (str(support["nc_sha256"]), str(inputs["nc_sha256"])),
        "mask": (str(support["mask_sha256"]), str(inputs["mask_sha256"])),
        "manifest": (str(support["manifest_sha256"]), manifest["manifest_sha256"]),
    }
    for name, (stored, expected) in checks.items():
        if stored != expected:
            hard.append(f"{subject}/{target}: support {name} mismatch")
    if str(support.get("input_sha256")) != str(scan["inputs"][target]["sha256"]):
        hard.append(f"{subject}/{target}: support input hash differs from scan")
    if int(support.get("n_support", -1)) != len(
        support["support_index_in_mask"]
    ):
        hard.append(f"{subject}/{target}: support n_support disagrees with index")
    if int(support.get("n_sessions", -1)) != EXPECTED_SESSIONS:
        hard.append(f"{subject}/{target}: support session count differs")
    index = support["support_index_in_mask"].astype(np.int64)
    if len(index) and (index.min() < 0 or index.max() >= int(inputs["n_mask"])):
        hard.append(f"{subject}/{target}: support index out of range")
    if len(np.unique(index)) != len(index):
        hard.append(f"{subject}/{target}: duplicate support index")
    index_sha = provenance_v2.sha256_object(index.tolist())
    if index_sha != str(support["support_index_sha256"]):
        hard.append(f"{subject}/{target}: support index hash mismatch")
    if provenance_v2.sha256_file(support_path) != units_row.get("support_file_sha256"):
        hard.append(f"{subject}/{target}: support file hash != analysis_units")
    record["n_support"] = int(len(index))

    # --- current NC / mask files equal the scan record ---------------------
    for key, input_key in (("nc", "nc_file"), ("mask", "mask_path")):
        current = PROJECT / str(inputs[input_key]) if not str(inputs[input_key]).startswith("/") else Path(str(inputs[input_key]))
        if not current.is_file():
            hard.append(f"{subject}/{target}: {key} file missing")
        elif provenance_v2.sha256_file(current) != str(
            inputs[f"{key}_sha256"]
        ):
            hard.append(f"{subject}/{target}: {key} file hash changed since scan")

    # --- session completeness ----------------------------------------------
    records = response_manifest["session_records"].get(target, [])
    record["n_session_records"] = len(records)
    if len(records) != EXPECTED_SESSIONS:
        hard.append(f"{subject}/{target}: {len(records)} session records != 30")
    recorded_sessions = {str(item.get("session")) for item in records}
    if recorded_sessions != set(scan["scanned_sessions"]):
        hard.append(f"{subject}/{target}: session record set differs from scan")
    expected_counts = session_counts(labels, sessions)
    for item in records:
        session = str(item.get("session"))
        if "n_trials" in item and int(item["n_trials"]) != expected_counts.get(session):
            hard.append(f"{subject}/{target}/{session}: n_trials mismatch")
    # beta/trials hashes recorded by scan must match the current files
    verify_session_files_once(subject, target, inputs, hard, session_file_cache)

    # --- segment-specific finiteness ---------------------------------------
    values = response_payload["responses"][:, npz_roi_index].astype(np.float64)
    record["finite_fraction"] = finite_fraction(values)
    if units_row["analysis_status"] == "unestimable":
        if len(index) != 0:
            hard.append(f"{subject}/{target}: unestimable but support is not empty")
        if np.isfinite(values).any():
            hard.append(f"{subject}/{target}: unestimable but response has values")
        record["segment_finite"] = None
        record["coverage_min"] = None
        record["test_target_sd"] = float("nan")
        record["target_reliability"] = None
        return record
    holdout_trials = np.isin(labels, np.asarray(sorted(holdout)))
    if group == "main":
        pool_rows = split["train_rows"]
    else:
        pool_rows = np.flatnonzero(~holdout_trials)
    segments = {
        "pool": pool_rows,
        "validation": split["val_rows"].ravel(),
        "test": split["test_rows"].ravel(),
        "holdout": np.flatnonzero(holdout_trials),
    }
    segments = {name: np.unique(rows) for name, rows in segments.items()}
    segment_finite = {}
    for name, rows in segments.items():
        if rows.size == 0:
            segment_finite[name] = None
            continue
        fraction = finite_fraction(values[rows])
        segment_finite[name] = fraction
        required = 1.0 if (finite_mode == "all" or name == "pool") else None
        if required is not None and fraction < required:
            hard.append(
                f"{subject}/{target}: {name} finite fraction {fraction:.4f} < {required}"
            )
    record["segment_finite"] = segment_finite
    coverage = [
        float(item.get("coverage_min", float("nan")))
        for item in records
        if not item.get("unestimable")
    ]
    record["coverage_min"] = float(np.nanmin(coverage)) if coverage else float("nan")
    if finite_mode == "all":
        if not np.isfinite(record["coverage_min"]) or record["coverage_min"] < COVERAGE_MIN:
            hard.append(
                f"{subject}/{target}: coverage_min {record['coverage_min']} < {COVERAGE_MIN}"
            )
    elif record["coverage_min"] < COVERAGE_MIN:
        soft.setdefault("coverage_below_min", []).append(f"{subject}/{target}")

    # --- reliability (soft diagnostic) -------------------------------------
    if units_row["analysis_status"] == "eligible":
        reliability = reliability_rel2(values, labels, split)
        record["target_reliability"] = reliability
        if not np.isfinite(reliability["rel2"]):
            soft.setdefault("reliability_missing", []).append(f"{subject}/{target}")
    else:
        record["target_reliability"] = None

    # --- test-target scale (soft diagnostic used by Gate 1b) --------------
    test_values = values[split["test_rows"]].mean(axis=1)
    record["test_target_sd"] = float(np.nanstd(test_values, ddof=0))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="audit laion-voxelz-v1 responses")
    parser.add_argument("--subject", required=True, choices=list(core.SUBJECTS))
    parser.add_argument("--select", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT_MANIFEST)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    selection = selector.parse_selector(args.select)
    finite_mode, _, _ = core.parse_variant(args.variant)
    out_root = args.out_root
    hard: list[str] = []
    soft: dict = {}

    manifest_path = out_root / "run_manifest.json"
    if not manifest_path.is_file():
        print(json.dumps({"passed": False, "hard": ["run_manifest.json missing"]}))
        return 20
    manifest = provenance_v2.validate_manifest(load_json(manifest_path))
    scope_path = out_root / "scope.json"
    if not scope_path.is_file():
        hard.append("scope.json missing")
    else:
        stored_scope = load_json(scope_path)
        if (
            stored_scope.get("scope") != selection.scope
            or list(stored_scope.get("requested_targets", [])) != list(selection.targets)
        ):
            hard.append(
                f"out-root scope {stored_scope.get('scope')} differs from "
                f"requested {selection.scope}"
            )
    if args.manifest is not None:
        other = provenance_v2.validate_manifest(load_json(args.manifest))
        if other["manifest_sha256"] != manifest["manifest_sha256"]:
            hard.append("audit manifest differs from --manifest")

    source = load_source(args.subject)
    shared = read_shared(args.metadata)
    holdout = read_holdout(args.holdout, args.subject)
    split = split_of(source["labels"], shared)
    core.validate_split_counts(
        split,
        source["labels"],
        shared,
        n_val=EXPECTED_N_VAL,
        n_test=EXPECTED_N_TEST,
    )
    fingerprint = core.split_fingerprints(source["labels"], shared, n_val=EXPECTED_N_VAL)

    scan = load_json(out_root / "scan" / args.subject / "split.json")
    if scan["manifest"]["manifest_sha256"] != manifest["manifest_sha256"]:
        hard.append("scan manifest differs from run manifest")
    if scan["sessions_partial"]:
        hard.append("scan is partial")
    if sorted(scan["scanned_sessions"]) != sorted(set(source["sessions"])):
        hard.append("scan sessions differ from raw source")
    if scan["scope"] != selection.scope:
        hard.append(f"scan scope {scan['scope']} != requested {selection.scope}")
    if list(scan["requested_targets"]) != list(selection.targets):
        hard.append("scan requested targets differ from selector")
    if list(scan["completed_targets"]) != list(scan["requested_targets"]):
        hard.append("scan did not complete all requested targets")
    if scan["split_fingerprints"] != fingerprint:
        hard.append("scan split fingerprint differs from raw source")
    if scan["source"]["sha256"] != source["sha256"]:
        hard.append("raw source hash differs from scan record")

    for target in selection.targets:
        record = scan["inputs"].get(target)
        if record is None:
            hard.append(f"scan input missing for {target}")
            continue
        path = Path(record["path"])
        path = path if path.is_absolute() else PROJECT / path
        if provenance_v2.sha256_file(path) != record["sha256"]:
            hard.append(f"scan input hash changed for {target}")

    primary = args.variant == PRIMARY_VARIANT
    units_rows = (
        analysis_units.read(analysis_units.path_for(out_root, args.subject))
        if primary
        else None
    )
    if primary:
        try:
            analysis_units.validate(units_rows, final_only=True)
        except analysis_units.AnalysisUnitsError as error:
            hard.append(f"analysis_units: {error}")

    records = []
    session_file_cache: dict = {}
    groups = {}
    for target in selection.targets:
        group, _ = selector.split_target(target)
        groups.setdefault(group, []).append(target)

    response_payloads = {}
    response_manifests = {}
    for group, targets in groups.items():
        response_path = out_root / args.variant / group / "roi_responses" / f"{args.subject}.npz"
        manifest_path_group = out_root / args.variant / group / "manifests" / f"{args.subject}.json"
        if not response_path.is_file() or not manifest_path_group.is_file():
            hard.append(f"missing response/manifest for {group}")
            continue
        payload = np.load(response_path, allow_pickle=True)
        record = load_json(manifest_path_group)
        response_payloads[group] = payload
        response_manifests[group] = record

        if record["provenance"]["manifest_sha256"] != manifest["manifest_sha256"]:
            hard.append(f"{group}: response manifest differs from run manifest")
        try:
            provenance_v2.validate_provenance_v2(record["provenance"])
        except provenance_v2.ProvenanceError as error:
            hard.append(f"{group}: {error}")
        if record["response_sha256"] != provenance_v2.sha256_file(response_path):
            hard.append(f"{group}: response file hash differs from manifest")
        if record["split_fingerprints"] != fingerprint:
            hard.append(f"{group}: response split fingerprint differs from raw source")
        if str(payload["manifest_sha256"]) != manifest["manifest_sha256"]:
            hard.append(f"{group}: response NPZ manifest differs")
        if list(payload["target_keys"].astype(str)) != list(targets):
            hard.append(f"{group}: response target order differs")
        if primary:
            if list(payload["analysis_status"].astype(str)) != [
                analysis_units.get(units_rows, target)["analysis_status"]
                for target in targets
            ]:
                hard.append(f"{group}: response status differs from analysis_units")
            expected_bundle = provenance_v2.canonical_container(
                {
                    f"{args.subject}/{group}:{selector.split_target(target)[1]}": analysis_units.get(units_rows, target)["support_file_sha256"]
                    for target in targets
                }
            )
        else:
            expected_bundle = provenance_v2.canonical_container(
                {
                    f"{args.subject}/{group}:{selector.split_target(target)[1]}": record["support_sha256"][target]
                    for target in targets
                }
            )
        if str(payload["support_bundle_sha256"]) != expected_bundle:
            hard.append(f"{group}: support bundle mismatch")
        if record.get("sessions_recorded") != EXPECTED_SESSIONS:
            hard.append(f"{group}: sessions_recorded != 30")
        if int(payload["responses"].shape[0]) != EXPECTED_TRIALS:
            hard.append(f"{group}: response trial count != 31856")

    for target in selection.targets:
        group, _ = selector.split_target(target)
        if group not in response_payloads:
            continue
        if primary:
            try:
                row = analysis_units.get(units_rows, target)
            except KeyError:
                hard.append(f"{target}: analysis_units row missing")
                continue
        else:
            payload = response_payloads[group]
            record = response_manifests[group]
            position = list(payload["target_keys"].astype(str)).index(target)
            row = {
                "analysis_status": str(payload["analysis_status"][position]),
                "support_file_sha256": record["support_sha256"][target],
                "response_sha256": record["response_sha256"],
                "split_sha256": record["split_fingerprints"]["split_sha256"],
                "n_support": int(record["n_support"][target]),
            }
        records.append(
            check_target(
                args.subject,
                target,
                args.variant,
                finite_mode,
                out_root,
                source,
                split,
                holdout,
                scan,
                response_payloads[group],
                response_manifests[group],
                row,
                manifest,
                hard,
                soft,
                session_file_cache,
                primary=primary,
            )
        )

    passed = not hard
    output = {
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "provenance_version": provenance_v2.PROVENANCE_VERSION,
        "pipeline_version": provenance_v2.PIPELINE_VERSION,
        "subject": args.subject,
        "scope": selection.scope,
        "requested_targets": list(selection.targets),
        "variant": args.variant,
        "finite_mode": finite_mode,
        "hard_failures": hard,
        "soft": {
            **soft,
            "insufficient": [r["target_key"] for r in records if r.get("status") == "insufficient"],
            "unestimable": [r["target_key"] for r in records if r.get("status") == "unestimable"],
        },
        "records": records,
        "passed": passed,
        "generated_at": time.strftime("%F %T"),
    }
    output_dir = out_root / "audit" / args.variant / args.subject
    provenance_v2.atomic_write_json(output_dir / "audit.json", output)
    print(json.dumps({"passed": passed, "hard_failures": hard, "soft": output["soft"]}, indent=2))
    return 0 if passed else 20


if __name__ == "__main__":
    raise SystemExit(main())
