#!/usr/bin/env python3
"""Prepare NSD data in the input format used by Gu et al.'s code release.

Inputs:
  - NSD betas_fithrf_GLMdenoise_RR NIfTI files
  - NSD function-localizer and retinotopic ROI atlases
  - NSD sorted stimulus matrices and trial-image sequence

Outputs, for each subject:
  S{n}_{train,val,test}_images.npy
  S{n}_{train,val,test}_responses.npy

The response files are pickled dictionaries whose values have shape (n, 1).
Image arrays have shape (n, 3, 227, 227), float32, and values in [0, 1].
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.io as sio

ROIS = ("V1v", "FFA1", "EBA", "PPA")
ROI_SPECS = {
    "V1v": ("prf-visualrois.nii.gz", 1),
    "FFA1": ("floc-faces.nii.gz", 2),
    "EBA": ("floc-bodies.nii.gz", 1),
    "PPA": ("floc-places.nii.gz", 2),
}
SESSION_COUNTS = {
    1: 40,
    2: 40,
    3: 32,
    4: 30,
    5: 40,
    6: 32,
    7: 40,
    8: 30,
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_design(nsd_root: Path):
    design = sio.loadmat(
        nsd_root / "nsddata" / "experiments" / "nsd" / "nsd_expdesign.mat"
    )
    subject_images = design["subjectim"]
    shared_global_0 = np.sort(design["sharedix"].ravel().astype(np.int64) - 1)
    master_ordering = design["masterordering"].ravel().astype(np.int64)

    sequences = {}
    repeat_maps = {}
    shared_sets = []
    for subject in range(1, 9):
        n_trials = 750 * SESSION_COUNTS[subject]
        # NSD's canonical trial order is:
        # subjectim[subject, masterordering[1:ntrials]] - 1 (to make it 0-based).
        local_indices = master_ordering[:n_trials] - 1
        trial_ids = subject_images[subject - 1, local_indices].astype(
            np.int64
        ) - 1
        unique_ids, counts = np.unique(trial_ids, return_counts=True)
        repeat_maps[subject] = {
            int(image_id): np.flatnonzero(trial_ids == image_id)
            for image_id in unique_ids
        }
        sequences[subject] = trial_ids
        shared_sets.append(
            {
                int(image_id)
                for image_id in shared_global_0
                if int(image_id) in repeat_maps[subject]
                and len(repeat_maps[subject][int(image_id)]) >= 2
            }
        )

    test_ids = np.array(sorted(set.intersection(*shared_sets)), dtype=np.int64)
    if len(test_ids) != 766:
        raise RuntimeError(f"Expected 766 shared test images, found {len(test_ids)}")

    return subject_images, shared_global_0, sequences, repeat_maps, test_ids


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
                f"subj{subject:02d} {roi}: zero voxels for {filename} label {label}"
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
    if tuple(image.shape) != tuple((*list(masks.values())[0].shape, 750)):
        raise RuntimeError(f"{path}: unexpected shape {image.shape}")
    for roi, affine in affines.items():
        if not np.allclose(image.affine, affine, atol=1e-4):
            raise RuntimeError(f"{path}: affine mismatch for {roi}")

    data = np.asanyarray(image.dataobj, dtype=np.float32)
    result = {}
    for roi, mask in masks.items():
        values = data[mask]
        result[roi] = np.mean(values, axis=0, dtype=np.float64).astype(np.float32)
    return session, result


def extract_responses(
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
    expected = SESSION_COUNTS[subject]
    sessions = list(range(1, expected + 1))
    per_session = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(extract_session, subject, session, beta_dir, masks, affines)
            for session in sessions
        ]
        for future in as_completed(futures):
            session, values = future.result()
            per_session[session] = values
            log(f"subj{subject:02d}: extracted session {session:02d}/{expected}")

    return {
        roi: np.concatenate([per_session[s][roi] for s in sessions], axis=0)
        for roi in ROIS
    }


def choose_val_ids(
    subject: int,
    subject_global_0: np.ndarray,
    shared_global_0: set[int],
    repeat_map: dict[int, np.ndarray],
) -> np.ndarray:
    nonshared = [
        int(image_id)
        for image_id in subject_global_0
        if int(image_id) not in shared_global_0
    ]
    eligible = [
        image_id for image_id in nonshared if len(repeat_map.get(image_id, ())) >= 2
    ]
    if len(eligible) < 500:
        raise RuntimeError(
            f"subj{subject:02d}: only {len(eligible)} eligible validation images"
        )
    rng = np.random.default_rng(1000 + subject)
    return np.sort(rng.choice(eligible, size=500, replace=False))


def make_split_indices(
    subject: int,
    subject_global_0: np.ndarray,
    shared_global_0: set[int],
    repeat_map: dict[int, np.ndarray],
    test_ids: np.ndarray,
):
    val_ids = choose_val_ids(
        subject, subject_global_0, shared_global_0, repeat_map
    )
    nonshared = np.array(
        [
            int(image_id)
            for image_id in subject_global_0
            if int(image_id) not in shared_global_0
        ],
        dtype=np.int64,
    )
    train_ids = np.setdiff1d(nonshared, val_ids, assume_unique=False)
    if len(train_ids) != 8500:
        raise RuntimeError(
            f"subj{subject:02d}: expected 8500 train images, found {len(train_ids)}"
        )

    # Some images assigned in the NSD design have zero presentations for
    # participants with fewer than 40 sessions. They contribute no response
    # rows but remain part of the prespecified 8,500-image training namespace.
    observed_train_trials = [
        repeat_map[image_id]
        for image_id in train_ids
        if image_id in repeat_map
    ]
    train_trials = np.sort(np.concatenate(observed_train_trials))

    rng = np.random.default_rng(2000 + subject)

    def pair_trials(ids: np.ndarray) -> np.ndarray:
        rows = []
        for image_id in ids:
            candidates = repeat_map[int(image_id)]
            rows.append(np.sort(rng.choice(candidates, size=2, replace=False)))
        return np.asarray(rows, dtype=np.int64)

    return train_ids, val_ids, test_ids, train_trials, pair_trials(val_ids), pair_trials(test_ids)


def write_responses(
    output_path: Path,
    responses: dict[str, np.ndarray],
) -> None:
    payload = {
        roi: np.asarray(responses[roi], dtype=np.float32).reshape(-1, 1)
        for roi in ROIS
    }
    np.save(output_path, payload, allow_pickle=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nsd-root", type=Path, default=Path("/nfs/z1/zhenlab/NSD")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "projects/revision/data/nsd_preprocessed/nsddata",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--reuse-responses",
        action="store_true",
        help="Reuse an existing S{n}_responses_all_trials.npy when available.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subject_images, shared_ids, sequences, repeat_maps, test_ids = load_design(
        args.nsd_root
    )
    shared_set = set(int(x) for x in shared_ids)
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as stream:
            manifest = json.load(stream)
    else:
        manifest = {}
    manifest["roi_labels"] = {
        roi: {"file": spec[0], "label": spec[1]}
        for roi, spec in ROI_SPECS.items()
    }
    manifest["test_image_ids_global_0based"] = test_ids.tolist()
    manifest.setdefault("subjects", {})

    for subject in args.subjects:
        started = time.monotonic()
        log(f"=== subj{subject:02d}: start ===")
        masks, affines = load_roi_masks(args.nsd_root, subject)
        all_response_path = (
            args.out_dir / f"S{subject}_responses_all_trials.npy"
        )
        if args.reuse_responses and all_response_path.exists():
            loaded = np.load(all_response_path, allow_pickle=True).tolist()
            responses = {
                roi: np.asarray(loaded[roi]).reshape(-1) for roi in ROIS
            }
            expected_rows = SESSION_COUNTS[subject] * 750
            if any(len(responses[roi]) != expected_rows for roi in ROIS):
                raise RuntimeError(
                    f"subj{subject:02d}: reused response length mismatch"
                )
            log(f"subj{subject:02d}: reused {all_response_path.name}")
        else:
            responses = extract_responses(
                args.nsd_root, subject, masks, affines, args.workers
            )
            write_responses(all_response_path, responses)

        subject_global_0 = subject_images[subject - 1].astype(np.int64) - 1
        feature_row_of_global = np.full(73000, -1, dtype=np.int32)
        feature_row_of_global[subject_global_0] = np.arange(
            len(subject_global_0), dtype=np.int32
        )
        train_ids, val_ids, _, train_trials, val_pairs, test_pairs = (
            make_split_indices(
                subject,
                subject_global_0,
                shared_set,
                repeat_maps[subject],
                test_ids,
            )
        )

        flat_trial_ids = sequences[subject]
        train_trial_image_ids = flat_trial_ids[train_trials].astype(np.int32)
        train_feature_rows = feature_row_of_global[train_trial_image_ids]
        val_feature_rows = feature_row_of_global[val_ids]
        test_feature_rows = feature_row_of_global[test_ids]
        if np.any(train_feature_rows < 0) or np.any(val_feature_rows < 0) or np.any(
            test_feature_rows < 0
        ):
            raise RuntimeError(f"subj{subject:02d}: feature-row mapping failed")

        # Training rows are single presentations, preserving repetitions.
        train_response = {
            roi: responses[roi][train_trials] for roi in ROIS
        }
        val_response = {
            roi: np.mean(responses[roi][val_pairs], axis=1) for roi in ROIS
        }
        test_response = {
            roi: np.mean(responses[roi][test_pairs], axis=1) for roi in ROIS
        }

        outputs = {
            "train": (train_response, train_ids),
            "val": (val_response, val_ids),
            "test": (test_response, test_ids),
        }
        subject_manifest = {}
        for split, (response_dict, ids) in outputs.items():
            response_path = args.out_dir / f"S{subject}_{split}_responses.npy"
            log(
                f"subj{subject:02d} {split}: "
                f"{len(response_dict['V1v'])} responses"
            )
            write_responses(response_path, response_dict)
            subject_manifest[split] = {
                "n_responses": int(len(response_dict["V1v"])),
                "n_unique_image_ids": int(len(ids)),
                "responses_path": str(response_path),
            }

        np.savez(
            args.out_dir / f"S{subject}_splits.npz",
            train_trials=train_trials.astype(np.int32),
            train_image_ids=train_ids.astype(np.int32),
            train_trial_image_ids=train_trial_image_ids,
            train_feature_rows=train_feature_rows,
            val_image_ids=val_ids.astype(np.int32),
            val_feature_rows=val_feature_rows,
            val_pair_trials=val_pairs.astype(np.int32),
            test_image_ids=test_ids.astype(np.int32),
            test_feature_rows=test_feature_rows,
            test_pair_trials=test_pairs.astype(np.int32),
        )

        subject_manifest["roi_voxel_counts"] = {
            roi: int(mask.sum()) for roi, mask in masks.items()
        }
        subject_manifest["resnet50_features_path"] = str(
            args.out_dir.parent / "features" / f"S{subject}_resnet50_features.npy"
        )
        subject_manifest["elapsed_seconds"] = round(
            time.monotonic() - started, 2
        )
        manifest["subjects"][f"subj{subject:02d}"] = subject_manifest
        with open(manifest_path, "w") as stream:
            json.dump(manifest, stream, indent=2)
        log(f"=== subj{subject:02d}: complete ===")

    return 0


if __name__ == "__main__":
    sys.exit(main())
