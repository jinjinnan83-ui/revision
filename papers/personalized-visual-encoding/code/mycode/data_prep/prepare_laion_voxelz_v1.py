#!/usr/bin/env python3
"""Build the frozen LAION voxel-z v1 responses (contract provenance-v2).

Stages
------
manifest  : build (or verify) the global protocol manifest and write it under
            ``<out-root>/run_manifest.json``.  Assets cover all five subjects,
            all seven ROI masks and all five NC maps, so the manifest does not
            depend on the selected scope.
scan      : pass 1. Read each session's 4D beta once, accumulate per-voxel
            finiteness / pool-SD checks, hash the NC map and ROI masks, write
            one ``*_inputs.npz`` per target plus split/manifest metadata.
freeze    : apply the pre-registered support rules and write fixed supports
            plus ``analysis_units.csv`` status fields.
responses : pass 2. Read each session again and write the two-step normalized
            ROI responses for one frozen variant.

Contract points enforced here:
  * group-qualified ``--select`` (bare FFA1 is illegal);
  * session enumeration -> exact raw-source comparison -> filter subset check;
  * beta_index schema must make the row order equal the volume order;
  * NC map must be on the 0-100 percent scale;
  * ``NC > 0`` is strictly greater for the ``all_nc0`` sensitivity;
  * support=0 / 1-19 / >=20 map to unestimable / insufficient / eligible;
  * every artifact records the provenance-v2 manifest and role hashes;
  * scan/support are written to a staging directory and published atomically.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import voxelz_v1_core as core  # noqa: E402
from common import analysis_units, provenance_v2, selector  # noqa: E402

LAION_ROOT = Path(
    os.environ.get("LAION_ROOT", "/nfs/z1/zhenlab/LAION-fMRI")
)
CODE_ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(
    os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
)
SOURCE_RESPONSES = PROJECT / "data" / "laion" / "roi_responses"
DEFAULT_OUT = PROJECT / "data" / "laion_voxelz_v1"
METADATA = LAION_ROOT / "stimuli" / "task-images_metadata.csv"
HOLDOUT_MANIFEST = PROJECT / "face_candidate_manifest.csv"
PREREG = PROJECT / "LAION_voxelz_v1_预注册与执行清单.md"
STIMULI = PROJECT / "data" / "laion" / "stimuli_227.npy"
STIMULI_ORDER = PROJECT / "data" / "laion" / "stimuli_227_order.json"

PROTOCOL_ID = "laion-voxelz-v1"
SCOPE_FILE = "scope.json"
PRIMARY_VARIANT = "all_nc20"
EXPECTED_SESSIONS = 30
EXPECTED_TRIALS = 31856
EXPECTED_N_VAL = core.EXPECTED_N_VAL
EXPECTED_N_TEST = core.EXPECTED_N_TEST
EXPECTED_HOLDOUT_MIN = 180
EXPECTED_HOLDOUT_MAX = 200
# overridable in tests; production always uses all five subjects
ASSET_SUBJECTS = list(core.SUBJECTS)
SEED_SCHEDULE = {
    "validation_seed": core.VALIDATION_SEED,
    "split_seed": core.VALIDATION_SEED,
    "model_seed": 0,
    "subset_seed": 7,
    "ensemble_repeat0_seed": 7,
    "ensemble_repeat_base": 1000,
    "reliability_seed": 20261119,
    "permutation_seed": 20261119,
    "biggan_calibration_offset": 1000,
}

ROI_SPECS = {
    "main": (
        ("V1v", "retinotopy", "label-V1v"),
        ("FFA1", "face", "label-FFA-1"),
        ("EBA", "body", "label-EBA"),
        ("PPA", "place", "label-PPA"),
    ),
    "face": (
        ("OFA", "face", "label-OFA"),
        ("FFA1", "face", "label-FFA-1"),
        ("FFA2", "face", "label-FFA-2"),
    ),
}


def log(message: str) -> None:
    print(f"[{time.strftime('%F %T')}] {message}", flush=True)


def ensure_scope(out_root: Path, selection: selector.Selection, stage: str, *, write: bool) -> None:
    """One out-root hosts exactly one selection scope.

    scan writes scope.json; every later stage must match it.  This prevents a
    later ``--select face`` run from overwriting ``scan/`` metadata written
    under ``--select main``.
    """
    path = Path(out_root) / SCOPE_FILE
    payload = {
        "scope": selection.scope,
        "requested_targets": list(selection.targets),
        "scope_partial": bool(selection.partial),
        "protocol_id": PROTOCOL_ID,
    }
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if (
            stored.get("scope") != payload["scope"]
            or list(stored.get("requested_targets", [])) != payload["requested_targets"]
        ):
            raise RuntimeError(
                f"{out_root} already hosts scope {stored.get('scope')} "
                f"{stored.get('requested_targets')}; requested "
                f"{payload['scope']} {payload['requested_targets']}. Use a "
                "separate --out-root per scope, or build the joint scope with "
                "--select all."
            )
        return
    if not write:
        raise RuntimeError(
            f"{out_root}/{SCOPE_FILE} is missing; run --stage scan before {stage}"
        )
    provenance_v2.atomic_write_json(path, payload)


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def resolve(record_path: str) -> Path:
    path = Path(record_path)
    return path if path.is_absolute() else PROJECT / path


# ---------------------------------------------------------------------------
# metadata / paths
# ---------------------------------------------------------------------------


def read_shared_names(path: Path = METADATA):
    frame = pd.read_csv(path)
    for column in ("image_name", "unique_or_shared"):
        if column not in frame.columns:
            raise RuntimeError(f"{path}: missing column {column}")
    names = frame["image_name"].astype(str).tolist()
    if len(names) != len(set(names)):
        raise RuntimeError(f"{path}: image_name is not unique")
    shared = set(
        frame.loc[frame["unique_or_shared"].eq("shared"), "image_name"].astype(str)
    )
    return shared, names


def read_holdout(subject: str, path: Path = HOLDOUT_MANIFEST):
    frame = pd.read_csv(path)
    required = {"subject", "image_name", "category"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{path}: missing columns {sorted(required)}")
    selected = frame.loc[frame["subject"].eq(subject)]
    return {str(row.image_name): str(row.category) for row in selected.itertuples()}


def session_dirs(subject: str):
    root = LAION_ROOT / "derivatives" / "glmsingle-tedana" / subject
    if not root.is_dir():
        raise FileNotFoundError(root)
    sessions = []
    for path in sorted(
        item
        for item in root.iterdir()
        if item.is_dir() and item.name.startswith("ses-")
    ):
        func_dir = path / "func"
        if not func_dir.is_dir():
            continue
        if not any(func_dir.glob("*SingletrialBetas*")):
            continue
        sessions.append((path.name, func_dir))
    return sessions


def one_match(pattern: str) -> Path:
    import glob

    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one match for {pattern}, found {len(matches)}"
        )
    return Path(matches[0])


def beta_path(func_dir: Path) -> Path:
    return one_match(str(func_dir / "*SingletrialBetas_statmap.nii.gz"))


def trials_path(func_dir: Path) -> Path:
    return one_match(str(func_dir / "*SingletrialBetas_trials.tsv"))


def nc_path(subject: str) -> Path:
    candidates = [
        LAION_ROOT
        / "derivatives"
        / "glmsingle-tedana"
        / subject
        / f"{subject}_task-images_space-T1w_desc-NoiseceilingAllrep_statmap.nii.gz",
        LAION_ROOT
        / "derivatives"
        / "glmsingle-tedana"
        / subject
        / "func"
        / f"{subject}_task-images_space-T1w_desc-NoiseceilingAllrep_statmap.nii.gz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    import glob

    matches = sorted(
        glob.glob(
            str(
                LAION_ROOT
                / "derivatives"
                / "glmsingle-tedana"
                / subject
                / "**"
                / "*NoiseceilingAllrep*statmap.nii.gz"
            ),
            recursive=True,
        )
    )
    if len(matches) == 1:
        return Path(matches[0])
    raise FileNotFoundError(
        f"could not resolve the NoiseceilingAllrep map for {subject}; tried "
        f"{candidates} and a recursive glob ({len(matches)} matches). Pass "
        "the file through the dataset layout instead of overriding it."
    )


def mask_path(subject: str, subdir: str, label: str) -> Path:
    return (
        LAION_ROOT
        / "derivatives"
        / "rois"
        / subject
        / subdir
        / f"{subject}_space-T1w_res-1pt8_{label}_mask.nii.gz"
    )


def load_mask(subject: str, subdir: str, label: str):
    path = mask_path(subject, subdir, label)
    if not path.is_file():
        raise FileNotFoundError(path)
    image = nib.load(str(path))
    mask = np.asanyarray(image.dataobj) > 0
    if not mask.any():
        raise RuntimeError(f"empty mask: {path}")
    return mask, np.asarray(image.affine), path


# ---------------------------------------------------------------------------
# manifest / assets
# ---------------------------------------------------------------------------


def build_assets(selection: selector.Selection, asset_subjects: list[str]) -> dict[str, Path]:
    """Assets required by the selected scope and subjects only."""
    unknown = sorted(set(asset_subjects) - set(core.SUBJECTS))
    if unknown:
        raise RuntimeError(f"unknown asset subjects: {unknown}")
    assets: dict[str, Path] = {
        "metadata": METADATA,
        "holdout_manifest": HOLDOUT_MANIFEST,
        "prereg": PREREG,
        "stimuli_227": STIMULI,
        "stimuli_order": STIMULI_ORDER,
    }
    for subject in asset_subjects:
        assets[f"raw_source/{subject}"] = SOURCE_RESPONSES / f"{subject}.npz"
        assets[f"nc/{subject}"] = nc_path(subject)
        for target in selection.targets:
            group, roi = selector.split_target(target)
            spec = next(row for row in ROI_SPECS[group] if row[0] == roi)
            assets[f"mask/{subject}/{group}:{roi}"] = mask_path(
                subject, spec[1], spec[2]
            )
    return assets


def build_manifest(
    out_root: Path,
    selection: selector.Selection,
    asset_subjects: list[str],
) -> dict:
    cache = out_root / "_manifest" / "asset_cache.json"
    hashes = provenance_v2.cached_asset_hashes(
        build_assets(selection, asset_subjects), cache
    )
    return provenance_v2.build_protocol_manifest(
        PROTOCOL_ID, CODE_ROOT, hashes, SEED_SCHEDULE, PREREG
    )


def write_manifest_stage(out_root: Path, manifest: dict) -> None:
    provenance_v2.atomic_write_json(out_root / "run_manifest.json", manifest)


def load_run_manifest(out_root: Path) -> dict:
    path = out_root / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} missing; run --stage manifest before any other stage"
        )
    return provenance_v2.validate_manifest(
        json.loads(path.read_text(encoding="utf-8"))
    )


def require_same_manifest(manifest: dict, stored: dict, where: str) -> None:
    try:
        provenance_v2.assert_same_manifest(manifest, stored)
    except provenance_v2.ProvenanceError as error:
        raise RuntimeError(f"{where}: {error}; rerun from a new namespace") from error


def stage_provenance(manifest: dict, environment: dict) -> dict:
    return {
        "provenance_version": provenance_v2.PROVENANCE_VERSION,
        "pipeline_version": provenance_v2.PIPELINE_VERSION,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "prep_code_sha256": manifest["prep_code_sha256"],
        "train_code_sha256": manifest["train_code_sha256"],
        "train_orchestration_sha256": manifest["train_orchestration_sha256"],
        "gate_code_sha256": manifest["gate_code_sha256"],
        "environment_sha256": environment["environment_sha256"],
    }


# ---------------------------------------------------------------------------
# source / pools
# ---------------------------------------------------------------------------


def load_source(subject: str) -> dict:
    path = SOURCE_RESPONSES / f"{subject}.npz"
    data = np.load(path, allow_pickle=True)
    required = ("responses", "roi_names", "session", "run", "beta_index", "image_label")
    missing = [name for name in required if name not in data]
    if missing:
        raise RuntimeError(f"{path}: missing fields {missing}")
    labels = np.asarray(data["image_label"]).astype(str)
    if len(labels) != EXPECTED_TRIALS:
        raise RuntimeError(f"{path}: expected {EXPECTED_TRIALS} trials, found {len(labels)}")
    return {
        "path": path,
        "sha256": provenance_v2.sha256_file(path),
        "labels": labels,
        "sessions": np.asarray(data["session"]).astype(str),
        "run": np.asarray(data["run"]).astype(str),
        "beta_index": np.asarray(data["beta_index"]).astype(np.int64),
    }


def build_pools(source: dict, shared: set[str], holdout: dict[str, str], metadata_names: list[str]):
    labels = source["labels"]
    unknown = sorted(set(labels) - set(metadata_names))
    if unknown:
        raise RuntimeError(
            f"trial labels missing from metadata ({len(unknown)}): {unknown[:5]}"
        )
    present = set(labels)
    missing_holdout = sorted(set(holdout) - present)
    if missing_holdout:
        raise RuntimeError(
            f"holdout images absent from the trial table ({len(missing_holdout)}): "
            f"{missing_holdout[:5]} — check file-name conventions"
        )
    if not (EXPECTED_HOLDOUT_MIN <= len(holdout) <= EXPECTED_HOLDOUT_MAX):
        raise RuntimeError(
            f"unexpected holdout count {len(holdout)}; expected "
            f"{EXPECTED_HOLDOUT_MIN}-{EXPECTED_HOLDOUT_MAX}"
        )
    categories = set(holdout.values())
    if not {"human_face", "animal_face"} <= categories:
        raise RuntimeError(f"holdout categories incomplete: {sorted(categories)}")

    split = core.split_sampling(labels, shared, n_val=EXPECTED_N_VAL)
    core.validate_split_counts(
        split,
        labels,
        shared,
        n_val=EXPECTED_N_VAL,
        n_test=EXPECTED_N_TEST,
    )
    holdout_trial = np.isin(labels, np.asarray(sorted(holdout)))
    _, inverse, counts, _ = core.unique_trials(labels)
    holdout_images = np.asarray(sorted(holdout))
    holdout_image_index = np.searchsorted(split["uniq"], holdout_images)
    if len(holdout_image_index) and not np.array_equal(
        split["uniq"][holdout_image_index], holdout_images
    ):
        raise RuntimeError("holdout image lookup failed")
    expected = int(counts[holdout_image_index].sum())
    if int(holdout_trial.sum()) != expected:
        raise RuntimeError(
            f"holdout trial count {int(holdout_trial.sum())} != sum of image "
            f"presentations {expected}"
        )
    return {
        "split": split,
        "pools": {
            "main": split["train_rows"],
            "face": np.flatnonzero(~holdout_trial).astype(np.int64),
        },
        "n_holdout_trials": int(holdout_trial.sum()),
        "n_holdout_images": len(holdout),
    }


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


def scan_subject(
    subject: str,
    out_root: Path,
    selection: selector.Selection,
    sessions_filter: set[str] | None,
    metadata: Path,
    holdout_manifest: Path,
    asset_subjects: list[str],
    gate_manifest: dict | None = None,
) -> None:
    started = time.time()
    if (out_root / SCOPE_FILE).is_file():
        ensure_scope(out_root, selection, "scan", write=False)
    manifest = build_manifest(out_root, selection, asset_subjects)
    if gate_manifest is not None:
        provenance_v2.assert_same_roles(manifest, gate_manifest)
    stored_path = out_root / "run_manifest.json"
    if stored_path.is_file():
        require_same_manifest(
            manifest,
            provenance_v2.validate_manifest(
                json.loads(stored_path.read_text(encoding="utf-8"))
            ),
            "scan",
        )
    else:
        write_manifest_stage(out_root, manifest)
    environment = provenance_v2.environment_snapshot()

    source = load_source(subject)
    shared, metadata_names = read_shared_names(metadata)
    holdout = read_holdout(subject, holdout_manifest)
    built = build_pools(source, shared, holdout, metadata_names)
    split, pools = built["split"], built["pools"]

    nc_file = nc_path(subject)
    nc_image = nib.load(str(nc_file))
    nc_data = np.asarray(nc_image.dataobj, dtype=np.float64)
    finite_nc = nc_data[np.isfinite(nc_data)]
    if finite_nc.size == 0:
        raise RuntimeError(f"{subject}: NC map contains no finite voxels")
    if finite_nc.max() <= 1.5:
        raise RuntimeError(
            f"{subject}: NC max={finite_nc.max():.3f}; expected 0-100 percent, "
            "got an apparent 0-1 map"
        )
    if finite_nc.min() < 0 or finite_nc.max() > 100:
        raise RuntimeError(f"{subject}: NC map outside [0,100]")
    nc_sha = provenance_v2.sha256_file(nc_file)

    states = {}
    for target in selection.targets:
        group, roi = selector.split_target(target)
        spec = next(row for row in ROI_SPECS[group] if row[0] == roi)
        mask, mask_affine, mask_file = load_mask(subject, spec[1], spec[2])
        if mask.shape != nc_data.shape:
            raise RuntimeError(f"{subject}/{target}: mask shape != NC shape")
        if not np.allclose(mask_affine, np.asarray(nc_image.affine)):
            raise RuntimeError(f"{subject}/{target}: mask/NC affine mismatch")
        states[target] = {
            "group": group,
            "roi": roi,
            "mask": mask,
            "mask_affine": mask_affine,
            "mask_file": mask_file,
            "mask_sha": provenance_v2.sha256_file(mask_file),
            "n_mask": int(mask.sum()),
            "nc_values": nc_data[mask],
            "finite_all": np.ones(int(mask.sum()), dtype=bool),
            "finite_pool": np.ones(int(mask.sum()), dtype=bool),
            "sd_ok": np.ones(int(mask.sum()), dtype=bool),
            "beta_sha": [],
            "trials_sha": [],
            "beta_path": [],
            "trials_path": [],
            "n_trials": [],
        }
        if not np.isfinite(states[target]["nc_values"]).all():
            raise RuntimeError(
                f"{subject}/{target}: NC contains non-finite values inside mask"
            )
        if (
            states[target]["nc_values"].min() < 0
            or states[target]["nc_values"].max() > 100
        ):
            raise RuntimeError(
                f"{subject}/{target}: mask NC values outside [0,100]"
            )
    log(f"{subject}: {len(selection.targets)} targets; NC {nc_file.name}")

    session_list = session_dirs(subject)
    if len(session_list) != EXPECTED_SESSIONS:
        raise RuntimeError(
            f"{subject}: expected {EXPECTED_SESSIONS} sessions, found {len(session_list)}"
        )
    rows_of = {
        session: np.flatnonzero(source["sessions"] == session)
        for session in np.unique(source["sessions"])
    }
    source_sessions = set(rows_of)
    disk_sessions = {name for name, _ in session_list}
    if source_sessions != disk_sessions:
        raise RuntimeError(
            f"{subject}: session mismatch; only on disk="
            f"{sorted(disk_sessions - source_sessions)}, only in source="
            f"{sorted(source_sessions - disk_sessions)}"
        )
    if sessions_filter is not None:
        unknown = sessions_filter - disk_sessions
        if unknown:
            raise RuntimeError(f"{subject}: filtered sessions not on disk: {sorted(unknown)}")
        session_list = [item for item in session_list if item[0] in sessions_filter]
        log(f"{subject}: SMOKE filter -> {[name for name, _ in session_list]}")

    order_records = []
    for index, (session, func_dir) in enumerate(session_list, start=1):
        rows = rows_of[session]
        bpath, tpath = beta_path(func_dir), trials_path(func_dir)
        trials = pd.read_csv(tpath, sep="\t")
        trials = trials.dropna(subset=["beta_index"]).copy()
        trials["beta_index"] = trials["beta_index"].astype(int)
        if len(trials) != len(rows):
            raise RuntimeError(
                f"{subject}/{session}: trials rows {len(trials)} != source rows {len(rows)}"
            )
        if not np.array_equal(trials["label"].astype(str).to_numpy(), source["labels"][rows]):
            raise RuntimeError(
                f"{subject}/{session}: trials.tsv labels differ from the raw source"
            )
        image = nib.load(str(bpath))
        n_volumes = int(image.shape[3])
        if len(trials) != n_volumes:
            raise RuntimeError(
                f"{subject}/{session}: trials rows {len(trials)} != beta volumes {n_volumes}"
            )
        diagnostics = core.trial_order_diagnostics(
            trials["beta_index"].to_numpy(), trials["run"].to_numpy(), n_volumes
        )
        if not diagnostics["valid"]:
            raise RuntimeError(
                f"{subject}/{session}: beta_index schema {diagnostics['schema']} "
                f"does not make row order equal volume order "
                f"(first mismatch={diagnostics['first_mismatch_index']}); "
                "v1 does not reorder"
            )
        order_records.append({"session": session, **diagnostics})

        reference_affine = next(iter(states.values()))["mask_affine"]
        if not np.allclose(np.asarray(image.affine), reference_affine):
            raise RuntimeError(
                f"{subject}/{session}: beta affine differs from the ROI mask grid"
            )
        data = np.asanyarray(image.dataobj, dtype=np.float32)
        beta_sha = provenance_v2.sha256_file(bpath)
        trials_sha = provenance_v2.sha256_file(tpath)
        for target, state in states.items():
            if tuple(data.shape[:3]) != tuple(state["mask"].shape):
                raise RuntimeError(f"{subject}/{session}/{target}: beta shape != mask shape")
            session_pool = core.session_pool_rows(
                source["sessions"], pools[state["group"]], session
            )
            pool_local = core.local_positions(rows, session_pool)
            vox = data[state["mask"], :]
            pool_vox = vox[:, pool_local]
            state["finite_all"] &= np.isfinite(vox).all(axis=1)
            state["finite_pool"] &= np.isfinite(pool_vox).all(axis=1)
            pool_sd = pool_vox.std(axis=1, ddof=0)
            state["sd_ok"] &= np.isfinite(pool_sd) & (pool_sd > core.SD_FLOOR)
            state["beta_sha"].append(beta_sha)
            state["trials_sha"].append(trials_sha)
            state["beta_path"].append(rel(bpath))
            state["trials_path"].append(rel(tpath))
            state["n_trials"].append(int(n_volumes))
        del data
        log(f"{subject}: scanned {index}/{len(session_list)} {session}")

    final_scan = out_root / "scan" / subject
    staging = final_scan.with_name(final_scan.name + f".staging-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    inputs_record = {}
    for target, state in states.items():
        output = staging / state["group"] / f"{state['roi']}_inputs.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output.with_name(
            f"{output.stem}.tmp-{os.getpid()}{output.suffix}"
        )
        np.savez_compressed(
            temporary_output,
            finite_all=state["finite_all"],
            finite_pool=state["finite_pool"],
            sd_ok=state["sd_ok"],
            nc_values=state["nc_values"].astype(np.float64),
            mask_flat_index=np.flatnonzero(state["mask"].reshape(-1)).astype(np.int64),
            n_mask=np.asarray(state["n_mask"]),
            nc_file=np.asarray(rel(nc_file)),
            nc_sha256=np.asarray(nc_sha),
            nc_min=np.asarray(float(finite_nc.min())),
            nc_max=np.asarray(float(finite_nc.max())),
            nc_median_in_mask=np.asarray(float(np.median(state["nc_values"]))),
            mask_path=np.asarray(rel(state["mask_file"])),
            mask_sha256=np.asarray(state["mask_sha"]),
            beta_sha256=np.asarray(state["beta_sha"], dtype=object),
            trials_sha256=np.asarray(state["trials_sha"], dtype=object),
            beta_path=np.asarray(state["beta_path"], dtype=object),
            trials_path=np.asarray(state["trials_path"], dtype=object),
            sessions=np.asarray([name for name, _ in session_list], dtype=object),
            n_trials=np.asarray(state["n_trials"], dtype=np.int64),
            subject=np.asarray(subject),
            group=np.asarray(state["group"]),
            roi=np.asarray(state["roi"]),
            target_key=np.asarray(target),
            source_sha256=np.asarray(source["sha256"]),
            manifest_sha256=np.asarray(manifest["manifest_sha256"]),
        )
        temporary_output.replace(output)
        inputs_record[target] = {
            "path": rel(final_scan / state["group"] / f"{state['roi']}_inputs.npz"),
            "sha256": provenance_v2.sha256_file(output),
            "group": state["group"],
            "roi": state["roi"],
            "sessions": [name for name, _ in session_list],
            "n_trials": state["n_trials"],
            "n_mask": state["n_mask"],
        }
        log(
            f"{subject}/{target}: mask={state['n_mask']} "
            f"finite_all={int(state['finite_all'].sum())} "
            f"finite_pool={int(state['finite_pool'].sum())} "
            f"sd_ok={int(state['sd_ok'].sum())}"
        )

    fingerprint = core.split_fingerprints(source["labels"], shared, n_val=EXPECTED_N_VAL)
    split_record = {
        "provenance": stage_provenance(manifest, environment),
        "manifest": manifest,
        "scope": selection.scope,
        "requested_targets": list(selection.targets),
        "completed_targets": list(selection.targets),
        "scope_partial": bool(selection.partial),
        "sessions_partial": bool(sessions_filter is not None),
        "expected_sessions": EXPECTED_SESSIONS,
        "scanned_sessions": [name for name, _ in session_list],
        "split_fingerprints": fingerprint,
        "n_holdout_trials": built["n_holdout_trials"],
        "n_holdout_images": built["n_holdout_images"],
        "source": {"path": rel(source["path"]), "sha256": source["sha256"]},
        "metadata": {"path": rel(metadata), "sha256": provenance_v2.sha256_file(metadata)},
        "holdout_manifest": {
            "path": rel(holdout_manifest),
            "sha256": provenance_v2.sha256_file(holdout_manifest),
        },
        "nc": {"path": rel(nc_file), "sha256": nc_sha},
        "inputs": inputs_record,
        "trial_order": order_records,
        "environment": environment,
        "generated_at": time.strftime("%F %T"),
        "seconds": round(time.time() - started, 1),
    }
    provenance_v2.atomic_write_json(staging / "split.json", split_record)
    provenance_v2.atomic_publish_dir(staging, final_scan)
    ensure_scope(out_root, selection, "scan", write=True)

    rows = analysis_units.initial_rows(subject, selection)
    for row in rows:
        row["manifest_sha256"] = manifest["manifest_sha256"]
        row["split_sha256"] = fingerprint["split_sha256"]
        row["n_trials"] = EXPECTED_TRIALS
        row["n_sessions"] = EXPECTED_SESSIONS
    analysis_units.update_checked(
        analysis_units.path_for(out_root, subject),
        rows,
        manifest_sha256=manifest["manifest_sha256"],
    )
    log(f"{subject}: scan complete in {time.time() - started:.0f}s")


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


def load_scan(out_root: Path, subject: str) -> dict:
    path = out_root / "scan" / subject / "split.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_scan(scan: dict, manifest: dict, selection: selector.Selection) -> None:
    require_same_manifest(manifest, scan["manifest"], "scan/manifest")
    if scan["sessions_partial"]:
        raise RuntimeError("scan is a smoke run (sessions_partial=true)")
    if scan["scope"] != selection.scope:
        raise RuntimeError(
            f"scan scope {scan['scope']} != requested {selection.scope}"
        )
    if list(scan["requested_targets"]) != list(selection.targets):
        raise RuntimeError("scan requested_targets differ from the selector")
    if list(scan["completed_targets"]) != list(scan["requested_targets"]):
        raise RuntimeError("scan did not complete all requested targets")
    if len(scan["scanned_sessions"]) != EXPECTED_SESSIONS:
        raise RuntimeError("scan does not cover all 30 sessions")
    for target, record in scan["inputs"].items():
        path = resolve(record["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if provenance_v2.sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"{target}: scan input hash changed")


def freeze_subject(
    subject: str,
    out_root: Path,
    selection: selector.Selection,
    variants: list[str],
    asset_subjects: list[str],
) -> None:
    ensure_scope(out_root, selection, "freeze", write=False)
    manifest = build_manifest(out_root, selection, asset_subjects)
    scan = load_scan(out_root, subject)
    verify_scan(scan, manifest, selection)
    if (out_root / "run_manifest.json").is_file():
        require_same_manifest(
            manifest,
            provenance_v2.validate_manifest(load_run_manifest(out_root)),
            "run_manifest",
        )

    if PRIMARY_VARIANT not in variants:
        raise RuntimeError(
            f"freeze must include the primary variant {PRIMARY_VARIANT!r} so "
            "analysis_units gets exactly one support definition"
        )
    final_support = out_root / "support" / subject
    staging = final_support.with_name(final_support.name + f".staging-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    updates, bundle = [], {}
    for target in selection.targets:
        group, roi = selector.split_target(target)
        record = scan["inputs"][target]
        inputs = np.load(resolve(record["path"]), allow_pickle=True)
        for variant in variants:
            finite_mode, threshold, comparator = core.parse_variant(variant)
            support = core.support_mask(
                inputs["finite_all"],
                inputs["finite_pool"],
                inputs["sd_ok"],
                inputs["nc_values"],
                finite_mode,
                threshold,
                comparator,
            )
            index = np.flatnonzero(support).astype(np.int32)
            n_support = int(len(index))
            if n_support == 0:
                status, reason = "unestimable", "support==0"
            elif n_support < core.MIN_SUPPORT_VOXELS:
                status, reason = "insufficient", f"support={n_support}<{core.MIN_SUPPORT_VOXELS}"
            else:
                status, reason = "eligible", ""
            output = staging / group / roi / f"{variant}.npz"
            output.parent.mkdir(parents=True, exist_ok=True)
            index_sha = provenance_v2.sha256_object(index.astype(np.int64).tolist())
            np.savez_compressed(
                output,
                support_index_in_mask=index,
                support_index_sha256=np.asarray(index_sha),
                n_support=np.asarray(n_support),
                n_mask=inputs["n_mask"],
                variant=np.asarray(variant),
                finite_mode=np.asarray(finite_mode),
                nc_threshold=np.asarray(float(threshold)),
                nc_comparator=np.asarray(comparator),
                subject=np.asarray(subject),
                group=np.asarray(group),
                roi=np.asarray(roi),
                target_key=np.asarray(target),
                mask_sha256=inputs["mask_sha256"],
                nc_sha256=inputs["nc_sha256"],
                input_sha256=np.asarray(record["sha256"]),
                n_sessions=np.asarray(len(scan["scanned_sessions"])),
                manifest_sha256=np.asarray(manifest["manifest_sha256"]),
            )
            file_sha = provenance_v2.sha256_file(output)
            final_path = out_root / "support" / subject / group / roi / f"{variant}.npz"
            bundle[f"{subject}/{group}:{roi}/{variant}"] = file_sha
            if variant == PRIMARY_VARIANT:
                updates.append(
                    {
                        "subject": subject,
                        "group": group,
                        "roi": roi,
                        "target_key": target,
                        "analysis_status": status,
                        "reason": reason,
                        "n_support": n_support,
                        "n_mask": int(inputs["n_mask"]),
                        "n_trials": EXPECTED_TRIALS,
                        "n_sessions": EXPECTED_SESSIONS,
                        "support_path": rel(final_path),
                        "support_file_sha256": file_sha,
                        "support_index_sha256": index_sha,
                    }
                )
            log(f"{subject}/{target}/{variant}: support={n_support} status={status}")
    provenance_v2.atomic_write_json(
        staging / "support_bundle.json",
        {
            "container_schema": provenance_v2.CONTAINER_SCHEMA,
            "support_bundle_sha256": provenance_v2.canonical_container(bundle),
            "entries": bundle,
            "manifest_sha256": manifest["manifest_sha256"],
        },
    )
    provenance_v2.atomic_publish_dir(staging, final_support)
    analysis_units.update_checked(
        analysis_units.path_for(out_root, subject),
        updates,
        manifest_sha256=manifest["manifest_sha256"],
    )
    log(f"{subject}: support frozen ({len(selection.targets)} targets x {len(variants)} variants)")


# ---------------------------------------------------------------------------
# responses
# ---------------------------------------------------------------------------


def verify_support(
    subject: str,
    target: str,
    group: str,
    roi: str,
    variant: str,
    support_path: Path,
    inputs,
    units_row: dict,
    manifest: dict,
    expected_input_sha256: str,
    require_units_hash: bool = True,
) -> tuple[np.ndarray, str]:
    data = np.load(support_path, allow_pickle=True)
    checks = {
        "subject": (str(data["subject"]), subject),
        "target": (str(data["target_key"]), target),
        "variant": (str(data["variant"]), variant),
        "group": (str(data["group"]), group),
        "roi": (str(data["roi"]), roi),
        "nc": (str(data["nc_sha256"]), str(inputs["nc_sha256"])),
        "mask": (str(data["mask_sha256"]), str(inputs["mask_sha256"])),
        "manifest": (str(data["manifest_sha256"]), manifest["manifest_sha256"]),
        "input": (str(data["input_sha256"]), str(expected_input_sha256)),
    }
    for name, (stored, expected) in checks.items():
        if stored != expected:
            raise RuntimeError(f"{support_path}: {name} mismatch")
    index = data["support_index_in_mask"].astype(np.int64)
    if int(data["n_support"]) != len(index):
        raise RuntimeError(f"{support_path}: n_support differs from support index")
    if int(data["n_sessions"]) != EXPECTED_SESSIONS:
        raise RuntimeError(f"{support_path}: session count mismatch")
    if len(index) and (index.min() < 0 or index.max() >= int(inputs["n_mask"])):
        raise RuntimeError(f"{support_path}: support index out of range")
    if len(np.unique(index)) != len(index):
        raise RuntimeError(f"{support_path}: duplicate support indices")
    index_sha = provenance_v2.sha256_object(index.tolist())
    if index_sha != str(data["support_index_sha256"]):
        raise RuntimeError(f"{support_path}: support index hash mismatch")
    if require_units_hash:
        if provenance_v2.sha256_file(support_path) != units_row.get("support_file_sha256"):
            raise RuntimeError(
                f"{support_path}: support file hash differs from analysis_units"
            )
    return index, index_sha


def responses_subject(
    subject: str,
    out_root: Path,
    selection: selector.Selection,
    variant: str,
    sessions_filter: set[str] | None,
    metadata: Path,
    holdout_manifest: Path,
    asset_subjects: list[str],
) -> None:
    if sessions_filter is not None:
        raise RuntimeError("responses does not accept --sessions; run a full scan")
    started = time.time()
    finite_mode, threshold, comparator = core.parse_variant(variant)
    ensure_scope(out_root, selection, "freeze", write=False)
    manifest = build_manifest(out_root, selection, asset_subjects)
    scan = load_scan(out_root, subject)
    verify_scan(scan, manifest, selection)
    if (out_root / "run_manifest.json").is_file():
        require_same_manifest(
            manifest,
            provenance_v2.validate_manifest(load_run_manifest(out_root)),
            "run_manifest",
        )
    environment = provenance_v2.environment_snapshot()

    source = load_source(subject)
    shared, metadata_names = read_shared_names(metadata)
    holdout = read_holdout(subject, holdout_manifest)
    built = build_pools(source, shared, holdout, metadata_names)
    split, pools = built["split"], built["pools"]
    is_primary = variant == PRIMARY_VARIANT
    units_rows = (
        analysis_units.read(analysis_units.path_for(out_root, subject))
        if is_primary
        else None
    )

    states = {}
    for target in selection.targets:
        group, roi = selector.split_target(target)
        support_path = out_root / "support" / subject / group / roi / f"{variant}.npz"
        if not support_path.is_file():
            raise FileNotFoundError(f"{support_path} missing; run --stage freeze")
        inputs = np.load(resolve(scan["inputs"][target]["path"]), allow_pickle=True)
        if is_primary:
            row = analysis_units.get(units_rows, target)
            index, index_sha = verify_support(
                subject, target, group, roi, variant, support_path, inputs,
                row, manifest, scan["inputs"][target]["sha256"],
                require_units_hash=True,
            )
        else:
            index, index_sha = verify_support(
                subject, target, group, roi, variant, support_path, inputs,
                {}, manifest, scan["inputs"][target]["sha256"],
                require_units_hash=False,
            )
            n_support = int(len(index))
            if n_support == 0:
                status, reason = "unestimable", "support==0"
            elif n_support < core.MIN_SUPPORT_VOXELS:
                status, reason = "insufficient", f"support={n_support}<{core.MIN_SUPPORT_VOXELS}"
            else:
                status, reason = "eligible", ""
            row = {
                "analysis_status": status,
                "reason": reason,
                "n_support": n_support,
                "n_mask": int(inputs["n_mask"]),
                "support_path": rel(support_path),
                "support_file_sha256": provenance_v2.sha256_file(support_path),
            }
        states[target] = {
            "group": group,
            "roi": roi,
            "row": row,
            "index": index,
            "index_sha": index_sha,
            "support_flat": inputs["mask_flat_index"][index],
            "n_support": int(len(index)),
            "records": [],
            "status": row["analysis_status"],
        }

    groups: dict[str, list[str]] = {}
    for target, state in states.items():
        groups.setdefault(state["group"], []).append(target)
    responses = {
        group: np.full((len(source["labels"]), len(targets)), np.nan, dtype=np.float32)
        for group, targets in groups.items()
    }
    session_list = session_dirs(subject)
    rows_of = {
        session: np.flatnonzero(source["sessions"] == session)
        for session in np.unique(source["sessions"])
    }
    if set(rows_of) != {name for name, _ in session_list}:
        raise RuntimeError(f"{subject}: session mismatch between source and beta tree")

    for index, (session, func_dir) in enumerate(session_list, start=1):
        rows = rows_of[session]
        image = nib.load(str(beta_path(func_dir)))
        n_volumes = int(image.shape[3])
        if len(rows) != n_volumes:
            raise RuntimeError(f"{subject}/{session}: source rows != beta volumes")
        data = np.asanyarray(image.dataobj, dtype=np.float32)
        flat = data.reshape(-1, n_volumes)
        for target, state in states.items():
            session_pool = core.session_pool_rows(
                source["sessions"], pools[state["group"]], session
            )
            pool = np.zeros(len(rows), dtype=bool)
            pool[core.local_positions(rows, session_pool)] = True
            if state["status"] == "unestimable":
                state["records"].append({"session": session, "unestimable": True})
                continue
            vox = flat[state["support_flat"], :]
            roi_z, stats = core.two_stage_normalize(
                vox, pool, finite_mode=finite_mode,
                coverage_min=core.DEFAULT_COVERAGE_MIN,
            )
            responses[state["group"]][rows, groups[state["group"]].index(target)] = roi_z
            state["records"].append({"session": session, **stats})
        del data, flat
        log(f"{subject}/{variant}: responses {index}/{len(session_list)} {session}")

    fingerprint = core.split_fingerprints(source["labels"], shared, n_val=EXPECTED_N_VAL)
    for group, targets in groups.items():
        output_dir = out_root / variant / group / "roi_responses"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{subject}.npz"
        values = responses[group]
        statuses = [states[target]["status"] for target in targets]
        roi_names = [states[target]["roi"] for target in targets]
        if finite_mode == "all":
            for column, target in enumerate(targets):
                if states[target]["status"] == "unestimable":
                    continue
                if not np.isfinite(values[:, column]).all():
                    raise RuntimeError(
                        f"{subject}/{target}: non-finite response under finite_mode=all"
                    )
        support_bundle = provenance_v2.canonical_container(
            {
                f"{subject}/{group}:{states[target]['roi']}": states[target]["row"]["support_file_sha256"]
                for target in targets
            }
        )
        temporary_output = output.with_name(
            f"{output.stem}.tmp-{os.getpid()}{output.suffix}"
        )
        np.savez_compressed(
            temporary_output,
            responses=values,
            roi_names=np.asarray(roi_names),
            target_keys=np.asarray(targets),
            analysis_status=np.asarray(statuses),
            session=source["sessions"],
            run=source["run"],
            beta_index=source["beta_index"],
            image_label=source["labels"],
            subject=np.asarray(subject),
            group=np.asarray(group),
            variant=np.asarray(variant),
            finite_mode=np.asarray(finite_mode),
            nc_threshold=np.asarray(float(threshold)),
            nc_comparator=np.asarray(comparator),
            support_sha256=np.asarray(
                [states[target]["row"]["support_file_sha256"] for target in targets]
            ),
            support_bundle_sha256=np.asarray(support_bundle),
            n_support=np.asarray(
                [states[target]["n_support"] for target in targets], dtype=np.int64
            ),
            manifest_sha256=np.asarray(manifest["manifest_sha256"]),
            normalization=np.asarray(
                "step1 per-voxel session z (pool) -> step2 ROI mean over fixed "
                "support -> step3 session z of ROI scalar (same pool)"
            ),
            normalization_pool=np.asarray(
                "training trials" if group == "main" else "non-holdout trials"
            ),
        )
        temporary_output.replace(output)
        response_sha = provenance_v2.sha256_file(output)
        payload = provenance_v2.provenance_payload(
            manifest,
            response_sha256=response_sha,
            split_sha256=fingerprint["split_sha256"],
            test_sampling_sha256=fingerprint["test_sampling_sha256"],
            support_sha256=support_bundle,
            support_bundle_sha256=support_bundle,
            stimuli_sha256=manifest["assets"].get("stimuli_227"),
            environment=environment,
        )
        provenance_v2.validate_provenance_v2(payload)
        manifest_record = {
            "provenance": payload,
            "subject": subject,
            "group": group,
            "variant": variant,
            "scope": selection.scope,
            "requested_targets": list(targets),
            "completed_targets": list(targets),
            "scope_partial": bool(selection.partial),
            "response_path": rel(output),
            "response_sha256": response_sha,
            "split_fingerprints": fingerprint,
            "test_sampling_sha256": fingerprint["test_sampling_sha256"],
            "support_bundle_sha256": support_bundle,
            "n_trials": int(len(source["labels"])),
            "roi_names": roi_names,
            "analysis_status": statuses,
            "n_support": {target: states[target]["n_support"] for target in targets},
            "support_sha256": {
                target: states[target]["row"]["support_file_sha256"] for target in targets
            },
            "session_records": {target: states[target]["records"] for target in targets},
            "sessions_expected": EXPECTED_SESSIONS,
            "sessions_recorded": len(session_list),
            "environment": environment,
            "generated_at": time.strftime("%F %T"),
            "seconds": round(time.time() - started, 1),
        }
        manifest_dir = out_root / variant / group / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        provenance_v2.atomic_write_json(manifest_dir / f"{subject}.json", manifest_record)
        log(f"{subject}/{group}: wrote {output}")

    if not is_primary:
        log(
            f"{subject}: responses for sensitivity variant {variant} written; "
            "analysis_units untouched (primary variant only)"
        )
        return
    updates = []
    response_sha_by_group = {}
    for target in selection.targets:
        state = states[target]
        group = state["group"]
        output = out_root / variant / group / "roi_responses" / f"{subject}.npz"
        if group not in response_sha_by_group:
            response_sha_by_group[group] = provenance_v2.sha256_file(output)
        updates.append(
            {
                "subject": subject,
                "group": group,
                "roi": state["roi"],
                "target_key": target,
                "analysis_status": state["status"],
                "reason": state["row"].get("reason", ""),
                "n_support": state["n_support"],
                "n_mask": state["row"].get("n_mask", ""),
                "n_trials": EXPECTED_TRIALS,
                "n_sessions": EXPECTED_SESSIONS,
                "response_path": rel(output),
                "response_sha256": response_sha_by_group[group],
                "split_sha256": fingerprint["split_sha256"],
                "support_path": state["row"].get("support_path", ""),
                "support_file_sha256": state["row"].get("support_file_sha256", ""),
                "support_index_sha256": state["index_sha"],
            }
        )
    rows = analysis_units.update_checked(
        analysis_units.path_for(out_root, subject),
        updates,
        manifest_sha256=manifest["manifest_sha256"],
    )
    analysis_units.validate(rows, final_only=True)
    log(f"{subject}: responses complete in {time.time() - started:.0f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="LAION voxel-z v1 responses")
    parser.add_argument("--subject", required=True, choices=list(core.SUBJECTS))
    parser.add_argument(
        "--stage",
        required=True,
        choices=("manifest", "scan", "freeze", "responses", "all"),
    )
    parser.add_argument("--select", required=True, help="main | face | all | main:V1v,...")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT_MANIFEST)
    parser.add_argument(
        "--variants",
        default="all_nc20,all_nc10,all_nc0,pool_nc20",
        help="comma separated support variants frozen in --stage freeze",
    )
    parser.add_argument("--variant", default=PRIMARY_VARIANT)
    parser.add_argument(
        "--asset-subjects",
        default=",".join(core.SUBJECTS),
        help="comma separated subjects whose raw/NC/mask assets enter the manifest",
    )
    parser.add_argument(
        "--gate-result",
        type=Path,
        default=None,
        help="optional gate1b_result.json; production must match its role hashes",
    )
    parser.add_argument(
        "--sessions",
        default=None,
        help="smoke-test only: scan a subset of sessions (marked partial)",
    )
    args = parser.parse_args()

    selection = selector.parse_selector(args.select)
    asset_subjects = [
        item.strip() for item in args.asset_subjects.split(",") if item.strip()
    ]
    if not asset_subjects:
        raise RuntimeError("--asset-subjects must not be empty")
    gate_manifest = None
    if args.gate_result is not None:
        gate_payload = provenance_v2.validate_gate_result(
            json.loads(args.gate_result.read_text(encoding="utf-8"))
        )
        if (
            gate_payload.get("subject") != "sub-01"
            or gate_payload.get("target") != "main:V1v"
            or gate_payload.get("variant") != PRIMARY_VARIANT
        ):
            raise RuntimeError(
                "Gate result must be the frozen sub-01/main:V1v/all_nc20 Gate 1b result"
            )
        gate_manifest = provenance_v2.validate_manifest(gate_payload["manifest"])
    sessions_filter = None
    if args.sessions:
        sessions_filter = {
            item.strip() for item in args.sessions.split(",") if item.strip()
        }
        log(f"{args.subject}: SMOKE session filter {sorted(sessions_filter)}")

    if args.stage == "manifest":
        manifest = build_manifest(args.out_root, selection, asset_subjects)
        if gate_manifest is not None:
            provenance_v2.assert_same_roles(manifest, gate_manifest)
        stored_manifest_path = args.out_root / "run_manifest.json"
        if stored_manifest_path.is_file():
            require_same_manifest(
                manifest,
                provenance_v2.validate_manifest(
                    json.loads(stored_manifest_path.read_text(encoding="utf-8"))
                ),
                "manifest",
            )
        else:
            write_manifest_stage(args.out_root, manifest)
        print(json.dumps(provenance_v2.manifest_summary(manifest), sort_keys=True))
        return 0
    if args.stage in ("scan", "all"):
        scan_subject(
            args.subject,
            args.out_root,
            selection,
            sessions_filter,
            args.metadata,
            args.holdout,
            asset_subjects,
            gate_manifest,
        )
    if args.stage in ("freeze", "all"):
        variants = [item.strip() for item in args.variants.split(",") if item.strip()]
        for variant in variants:
            core.parse_variant(variant)
        freeze_subject(
            args.subject, args.out_root, selection, variants, asset_subjects
        )
    if args.stage in ("responses", "all"):
        responses_subject(
            args.subject,
            args.out_root,
            selection,
            args.variant,
            sessions_filter,
            args.metadata,
            args.holdout,
            asset_subjects,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
