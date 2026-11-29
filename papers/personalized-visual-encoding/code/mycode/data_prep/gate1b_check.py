#!/usr/bin/env python3
"""Gate 1b check for laion-voxelz-v1.

Reads the audit JSON, the analysis_units row, the response artifact, the
training CSV/checkpoint/provenance sidecar and the frozen run manifest, and
writes an immutable ``gate1b_result.json``.

Exit code: 0 = gate passed, 20 = hard failure.  There is no soft pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import voxelz_v1_core as core  # noqa: E402
from common import analysis_units, provenance_v2, selector  # noqa: E402

PROJECT = Path(
    os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
)
SD_RANGE = core.GATE_TEST_TARGET_SD_RANGE
EXPECTED_SESSIONS = 30
PAYLOAD_KEYS = (
    "provenance_version",
    "pipeline_version",
    "protocol_id",
    "manifest_sha256",
    "prep_code_sha256",
    "train_code_sha256",
    "train_orchestration_sha256",
    "gate_code_sha256",
    "response_sha256",
    "split_sha256",
    "test_sampling_sha256",
)


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path: Path) -> str:
    return provenance_v2.sha256_file(path) if path.is_file() else "missing"


def resolve_project_path(value: str) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT / path


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1b check")
    parser.add_argument("--gate-root", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--target", default="main:V1v")
    parser.add_argument("--variant", default="all_nc20")
    parser.add_argument("--training-dir", type=Path, required=True)
    args = parser.parse_args()

    gate_root = args.gate_root
    data_root = gate_root / "data"
    hard: list[str] = []
    checks: dict = {}

    manifest_path = data_root / "run_manifest.json"
    audit_path = data_root / "audit" / args.variant / args.subject / "audit.json"
    scan_path = data_root / "scan" / args.subject / "split.json"
    units_path = analysis_units.path_for(data_root, args.subject)
    missing = [
        str(path)
        for path in (manifest_path, audit_path, scan_path, units_path)
        if not path.is_file()
    ]
    if missing:
        print(json.dumps({"passed": False, "hard_failures": [f"missing {p}" for p in missing]}))
        return 20
    try:
        manifest = provenance_v2.validate_manifest(load_json(manifest_path))
        audit = load_json(audit_path)
        scan = load_json(scan_path)
        units = analysis_units.read(units_path)
    except Exception as error:
        print(json.dumps({"passed": False, "hard_failures": [f"unreadable Gate input: {error}"]}))
        return 20
    try:
        row = analysis_units.get(units, args.target)
    except KeyError:
        print(json.dumps({"passed": False, "hard_failures": [f"analysis_units missing {args.target}"]}))
        return 20
    selection = selector.parse_selector(args.target)
    group, roi = selector.split_target(args.target)

    checks["audit_passed"] = bool(audit.get("passed"))
    if not audit.get("passed"):
        hard.append(f"audit failed: {audit.get('hard_failures')}")
    if audit.get("manifest_sha256") != manifest["manifest_sha256"]:
        hard.append("audit manifest differs from run manifest")
    record = next(
        (item for item in audit.get("records", []) if item.get("target_key") == args.target),
        None,
    )
    if record is None:
        hard.append("audit record for the target is missing")
        record = {}
    checks["status"] = row["analysis_status"]
    if row.get("manifest_sha256") != manifest["manifest_sha256"]:
        hard.append("analysis_units manifest differs from run manifest")
    if row["analysis_status"] != "eligible":
        hard.append(f"target status is {row['analysis_status']}, not eligible")
    if record.get("status") != "eligible":
        hard.append("audit status is not eligible")

    segments = record.get("segment_finite") or {}
    for name in ("pool", "validation", "test"):
        value = segments.get(name)
        if value is None or float(value) < 1.0:
            hard.append(f"segment {name} is not fully finite ({value})")
    coverage = record.get("coverage_min")
    checks["coverage_min"] = coverage
    if coverage is None or not np.isfinite(coverage) or float(coverage) < core.DEFAULT_COVERAGE_MIN:
        hard.append(f"coverage_min {coverage} < {core.DEFAULT_COVERAGE_MIN}")
    sd = record.get("test_target_sd")
    checks["test_target_sd"] = sd
    if sd is None or not (SD_RANGE[0] <= float(sd) <= SD_RANGE[1]):
        hard.append(f"test target SD {sd} outside {SD_RANGE}")

    response_dir = data_root / args.variant / group / "roi_responses"
    response_manifest_path = data_root / args.variant / group / "manifests" / f"{args.subject}.json"
    if not response_manifest_path.is_file():
        hard.append("response manifest missing")
        response_manifest = {}
    else:
        try:
            response_manifest = load_json(response_manifest_path)
        except Exception as error:
            response_manifest = {}
            hard.append(f"response manifest unreadable: {error}")
    response_path = response_dir / f"{args.subject}.npz"
    if not response_path.is_file():
        hard.append("response NPZ missing")
        response_sha = None
        response_payload = None
    else:
        response_sha = provenance_v2.sha256_file(response_path)
        try:
            response_payload = np.load(response_path, allow_pickle=True)
        except Exception as error:
            response_payload = None
            hard.append(f"response NPZ unreadable: {error}")
        checks["response_sha256"] = response_sha
        if row.get("response_sha256") != response_sha:
            hard.append("analysis_units response hash differs")
        if response_manifest.get("response_sha256") != response_sha:
            hard.append("response manifest hash differs")
        if response_payload is not None:
            if str(response_payload["manifest_sha256"]) != manifest["manifest_sha256"]:
                hard.append("response NPZ manifest differs")
            target_keys = list(response_payload["target_keys"].astype(str))
            if args.target not in target_keys:
                hard.append("target missing from the response NPZ")
            else:
                index = target_keys.index(args.target)
                if str(response_payload["analysis_status"][index]) != "eligible":
                    hard.append("response NPZ status is not eligible")
    if response_manifest:
        try:
            provenance_v2.validate_provenance_v2(response_manifest["provenance"])
            provenance_v2.validate_payload_against_manifest(
                response_manifest["provenance"], manifest
            )
        except provenance_v2.ProvenanceError as error:
            hard.append(f"response manifest provenance invalid: {error}")

    sidecar_path = args.training_dir / f"provenance_{args.subject}_{roi}_imagenet.json"
    csv_path = args.training_dir / f"res_{args.subject}_{roi}_imagenet.csv"
    ckpt_path = args.training_dir / f"ckpt_{args.subject}_{roi}_imagenet.pt"
    if not sidecar_path.is_file():
        hard.append("training provenance sidecar missing")
        sidecar = {}
    else:
        try:
            sidecar = load_json(sidecar_path)
        except Exception as error:
            sidecar = {}
            hard.append(f"training provenance sidecar unreadable: {error}")
    try:
        provenance_v2.validate_provenance_v2(sidecar)
        provenance_v2.validate_payload_against_manifest(sidecar, manifest)
    except provenance_v2.ProvenanceError as error:
        hard.append(f"training provenance invalid: {error}")
    if not ckpt_path.is_file():
        hard.append("checkpoint missing")
    if not csv_path.is_file():
        hard.append("training CSV missing")
        frame = pd.DataFrame()
    else:
        try:
            frame = pd.read_csv(csv_path)
        except Exception as error:
            frame = pd.DataFrame()
            hard.append(f"training CSV unreadable: {error}")

    if len(frame) != 1:
        hard.append(f"training CSV has {len(frame)} rows, expected exactly 1")
    else:
        row_values = frame.iloc[0]
        for key in PAYLOAD_KEYS:
            if str(row_values.get(key)) != str(sidecar.get(key)):
                hard.append(f"CSV {key} differs from sidecar")
        checks["train_r"] = float(row_values.get("train_r", np.nan))
        checks["best_val_r"] = float(row_values.get("best_val_r", np.nan))
        checks["test_r"] = float(row_values.get("test_r", np.nan))
        for name, value in checks.items():
            if isinstance(value, float) and not np.isfinite(value):
                hard.append(f"non-finite {name}")
        if np.isfinite(checks.get("test_r", np.nan)):
            if checks["test_r"] <= 0:
                hard.append("test correlation is not positive")
        if np.isfinite(checks.get("best_val_r", np.nan)) and checks["best_val_r"] <= 0:
            hard.append("validation correlation is not positive")
        if row.get("split_sha256") != str(sidecar.get("split_sha256")):
            hard.append("analysis_units split hash differs from training sidecar")
        if response_sha is None or sidecar.get("response_sha256") != response_sha:
            hard.append("training sidecar response hash differs from current response")
        if str(sidecar.get("response_sha256")) != str(row.get("response_sha256")):
            hard.append("training sidecar response hash differs from analysis_units")
        if str(sidecar.get("test_sampling_sha256")) != str(
            response_manifest.get("test_sampling_sha256")
        ):
            hard.append("training sidecar test-sampling hash differs from response manifest")
        if row.get("support_file_sha256") != str(sidecar.get("support_file_sha256")):
            hard.append("analysis_units support hash differs from training sidecar")
        support_path = (
            data_root
            / "support"
            / args.subject
            / group
            / roi
            / f"{args.variant}.npz"
        )
        if file_sha(support_path) != str(sidecar.get("support_file_sha256")):
            hard.append("current support file hash differs from training sidecar")

    if ckpt_path.is_file():
        try:
            import torch

            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            checkpoint_provenance = checkpoint.get("provenance", {})
            provenance_v2.validate_provenance_v2(checkpoint_provenance)
            provenance_v2.validate_payload_against_manifest(
                checkpoint_provenance, manifest
            )
        except Exception as error:
            hard.append(f"checkpoint provenance invalid: {error}")
        else:
            for key in PAYLOAD_KEYS:
                if str(checkpoint_provenance.get(key)) != str(sidecar.get(key)):
                    hard.append(f"checkpoint {key} differs from sidecar")

    scan_input_record = (scan.get("inputs") or {}).get(args.target, {})
    scan_input_path = (
        resolve_project_path(scan_input_record["path"])
        if scan_input_record.get("path")
        else data_root / "scan" / args.subject / "missing_input.npz"
    )
    input_payload = (
        np.load(scan_input_path, allow_pickle=True)
        if scan_input_path.is_file()
        else {}
    )
    input_keys = set(input_payload.files) if hasattr(input_payload, "files") else set(input_payload)
    nc_path = (
        resolve_project_path(str(input_payload["nc_file"]))
        if "nc_file" in input_keys
        else data_root / "missing_nc.nii.gz"
    )
    mask_path = (
        resolve_project_path(str(input_payload["mask_path"]))
        if "mask_path" in input_keys
        else data_root / "missing_mask.nii.gz"
    )
    for label, path in (
        ("scan input", scan_input_path),
        ("NC map", nc_path),
        ("ROI mask", mask_path),
    ):
        if not path.is_file():
            hard.append(f"{label} missing: {path}")
    evidence_paths = {
        "run_manifest": data_root / "run_manifest.json",
        "scope": data_root / "scope.json",
        "scan_split": scan_path,
        "scan_input": scan_input_path,
        "nc": nc_path,
        "mask": mask_path,
        "audit_json": audit_path,
        "analysis_units": analysis_units.path_for(data_root, args.subject),
        "response_manifest": response_manifest_path,
        "response_npz": response_path,
        "support_npz": data_root
        / "support"
        / args.subject
        / group
        / roi
        / f"{args.variant}.npz",
        "training_sidecar": sidecar_path,
        "training_csv": csv_path,
        "training_ckpt": ckpt_path,
    }
    beta_paths = list(input_payload.get("beta_path", [])) if hasattr(input_payload, "get") else []
    trials_paths = list(input_payload.get("trials_path", [])) if hasattr(input_payload, "get") else []
    if len(beta_paths) != EXPECTED_SESSIONS or len(trials_paths) != EXPECTED_SESSIONS:
        hard.append("scan input does not contain all 30 beta/trials paths")
    for position, (beta_value, trials_value) in enumerate(
        zip(beta_paths, trials_paths)
    ):
        beta_path = resolve_project_path(str(beta_value))
        trials_path = resolve_project_path(str(trials_value))
        evidence_paths[f"beta_{position:02d}"] = beta_path
        evidence_paths[f"trials_{position:02d}"] = trials_path
        if not beta_path.is_file():
            hard.append(f"beta file missing: {beta_path}")
        if not trials_path.is_file():
            hard.append(f"trials file missing: {trials_path}")
    artifact_sha256 = {
        name: file_sha(path) for name, path in sorted(evidence_paths.items())
    }
    evidence_bundle_sha256 = provenance_v2.canonical_container(artifact_sha256)

    result = {
        "manifest": manifest,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "provenance_version": provenance_v2.PROVENANCE_VERSION,
        "pipeline_version": provenance_v2.PIPELINE_VERSION,
        "subject": args.subject,
        "target": args.target,
        "variant": args.variant,
        "scope": selection.scope,
        "checks": checks,
        "artifact_sha256": artifact_sha256,
        "evidence_bundle_sha256": evidence_bundle_sha256,
        "hard_failures": hard,
        "gate_data_passed": bool(
            audit.get("passed") and record.get("status") == "eligible"
        ),
        "gate_provenance_passed": bool(
            provenance_v2.PROVENANCE_VERSION == sidecar.get("provenance_version")
            and manifest["manifest_sha256"] == sidecar.get("manifest_sha256")
        ),
        "gate_training_passed": bool(
            len(frame) == 1
            and np.isfinite(checks.get("test_r", np.nan))
            and np.isfinite(checks.get("best_val_r", np.nan))
        ),
        "passed": not hard,
        "generated_at": time.strftime("%F %T"),
    }
    result = provenance_v2.finalize_gate_result(result)
    output = gate_root / "gate1b_result.json"
    if output.is_file():
        try:
            existing = provenance_v2.validate_gate_result(
                load_json(output), require_passed=False
            )
        except provenance_v2.ProvenanceError as error:
            print(json.dumps({"passed": False, "error": f"invalid existing Gate result: {error}"}))
            return 20
        if existing.get("result_sha256") != result["result_sha256"]:
            print(
                json.dumps(
                    {
                        "passed": False,
                        "error": "Gate evidence changed; new namespace required",
                    }
                )
            )
            return 20
        print(json.dumps({"passed": bool(existing["passed"]), "reused": True}, indent=2))
        return 0 if existing["passed"] else 20
    provenance_v2.atomic_write_json(output, result)
    print(json.dumps({"passed": result["passed"], "hard_failures": hard, "checks": checks}, indent=2))
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
