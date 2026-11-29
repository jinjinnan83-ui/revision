#!/usr/bin/env python3
"""Add NSD OFA and FFA2 ROI responses without changing the existing splits.

The current preprocessed NSD directory stores V1v, FFA1, EBA and PPA responses.
This script reuses each subject's existing split file and computes only the
OFA (`floc-faces` label 1) and FFA2 (`floc-faces` label 3) regional mean
responses from the same single-trial beta files.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np


ROI_SPECS = {
    "OFA": ("floc-faces.nii.gz", 1),
    "FFA2": ("floc-faces.nii.gz", 3),
}
SESSION_COUNTS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_roi_masks(nsd_root: Path, subject: int):
    roi_dir = (
        nsd_root
        / "nsddata"
        / "ppdata"
        / f"subj{subject:02d}"
        / "func1pt8mm"
        / "roi"
    )
    masks = {}
    affines = {}
    for roi, (filename, label) in ROI_SPECS.items():
        image = nib.load(str(roi_dir / filename))
        labels = np.asanyarray(image.dataobj)
        mask = labels == label
        n_voxels = int(mask.sum())
        if n_voxels == 0:
            raise RuntimeError(
                f"subj{subject:02d} {roi}: zero voxels in {filename} label {label}"
            )
        masks[roi] = mask
        affines[roi] = image.affine
        log(
            f"subj{subject:02d} {roi}: {n_voxels} voxels "
            f"from {filename} label {label}"
        )
    return masks, affines


def extract_session(
    subject: int,
    session: int,
    beta_dir: Path,
    masks: dict[str, np.ndarray],
    affines: dict[str, np.ndarray],
):
    path = beta_dir / f"betas_session{session:02d}.nii.gz"
    image = nib.load(str(path))
    expected_shape = (*next(iter(masks.values())).shape, 750)
    if tuple(image.shape) != expected_shape:
        raise RuntimeError(f"{path}: unexpected shape {image.shape}")
    for roi, affine in affines.items():
        if not np.allclose(image.affine, affine, atol=1e-4):
            raise RuntimeError(f"{path}: affine mismatch for {roi}")

    data = np.asanyarray(image.dataobj, dtype=np.float32)
    responses = {
        roi: np.mean(data[mask], axis=0, dtype=np.float64).astype(np.float32)
        for roi, mask in masks.items()
    }
    return session, responses


def extract_all_trials(
    nsd_root: Path,
    subject: int,
    masks: dict[str, np.ndarray],
    affines: dict[str, np.ndarray],
    workers: int,
) -> dict[str, np.ndarray]:
    beta_dir = (
        nsd_root
        / "nsddata_betas"
        / "ppdata"
        / f"subj{subject:02d}"
        / "func1pt8mm"
        / "betas_fithrf_GLMdenoise_RR"
    )
    sessions = list(range(1, SESSION_COUNTS[subject] + 1))
    per_session = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(extract_session, subject, session, beta_dir, masks, affines)
            for session in sessions
        ]
        for future in as_completed(futures):
            session, responses = future.result()
            per_session[session] = responses
            log(f"subj{subject:02d}: extracted {session:02d}/{len(sessions)}")
    return {
        roi: np.concatenate([per_session[s][roi] for s in sessions], axis=0)
        for roi in ROI_SPECS
    }


def write_response_dict(path: Path, responses: dict[str, np.ndarray]) -> None:
    payload = {
        roi: np.asarray(responses[roi], dtype=np.float32).reshape(-1, 1)
        for roi in ROI_SPECS
    }
    np.save(path, payload, allow_pickle=True)


def process_subject(
    subject: int,
    nsd_root: Path,
    source_prepared: Path,
    output_prepared: Path,
    workers: int,
) -> None:
    started = time.monotonic()
    output_prepared.mkdir(parents=True, exist_ok=True)
    split_source = source_prepared / f"S{subject}_splits.npz"
    split_target = output_prepared / f"S{subject}_splits.npz"
    if not split_source.exists():
        raise FileNotFoundError(split_source)
    split = np.load(split_source)

    expected_paths = [
        output_prepared / f"S{subject}_responses_all_trials.npy",
        output_prepared / f"S{subject}_train_responses.npy",
        output_prepared / f"S{subject}_val_responses.npy",
        output_prepared / f"S{subject}_test_responses.npy",
    ]
    if all(path.exists() for path in expected_paths) and split_target.exists():
        log(f"subj{subject:02d}: existing outputs complete; skipping")
        return

    masks, affines = load_roi_masks(nsd_root, subject)
    all_responses = extract_all_trials(
        nsd_root,
        subject,
        masks,
        affines,
        workers,
    )
    write_response_dict(expected_paths[0], all_responses)

    train_trials = split["train_trials"].astype(np.int64)
    val_pairs = split["val_pair_trials"].astype(np.int64)
    test_pairs = split["test_pair_trials"].astype(np.int64)
    train_responses = {
        roi: all_responses[roi][train_trials] for roi in ROI_SPECS
    }
    val_responses = {
        roi: all_responses[roi][val_pairs].mean(axis=1) for roi in ROI_SPECS
    }
    test_responses = {
        roi: all_responses[roi][test_pairs].mean(axis=1) for roi in ROI_SPECS
    }
    write_response_dict(expected_paths[1], train_responses)
    write_response_dict(expected_paths[2], val_responses)
    write_response_dict(expected_paths[3], test_responses)
    shutil.copy2(split_source, split_target)

    subject_metadata = {
        "roi_labels": {
            roi: {"file": spec[0], "label": spec[1]}
            for roi, spec in ROI_SPECS.items()
        },
        "roi_voxel_counts": {
            roi: int(mask.sum()) for roi, mask in masks.items()
        },
        "train_responses": int(len(train_trials)),
        "val_responses": int(len(val_pairs)),
        "test_responses": int(len(test_pairs)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (output_prepared / f"S{subject}_face_roi_manifest.json").write_text(
        json.dumps(subject_metadata, indent=2)
    )
    log(f"subj{subject:02d}: complete in {time.monotonic() - started:.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument(
        "--nsd-root",
        type=Path,
        default=Path("/nfs/z1/zhenlab/NSD"),
    )
    parser.add_argument(
        "--source-prepared",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "data"
        / "nsd_preprocessed"
        / "nsddata",
    )
    parser.add_argument(
        "--output-prepared",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "data"
        / "nsd_preprocessed_face_rois"
        / "nsddata",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if any(subject not in SESSION_COUNTS for subject in args.subjects):
        parser.error("--subjects must contain only IDs 1 through 8")

    for subject in args.subjects:
        process_subject(
            subject,
            args.nsd_root,
            args.source_prepared,
            args.output_prepared,
            args.workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
