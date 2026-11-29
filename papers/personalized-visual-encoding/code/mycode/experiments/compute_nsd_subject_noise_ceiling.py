#!/usr/bin/env python3
"""Compute participant-level NSD noise ceilings from the fixed reproduction split."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import pearsonr

SUBJECTS = tuple(range(1, 9))
ROIS = ("V1v", "FFA1", "EBA", "PPA")
SESSION_COUNTS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nsd-root",
        type=Path,
        default=Path("/nfs/z1/zhenlab/NSD"),
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path.home()
        / "projects/revision/data/nsd_preprocessed/nsddata",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    design = sio.loadmat(
        args.nsd_root / "nsddata/experiments/nsd/nsd_expdesign.mat"
    )
    subject_image_0based = design["subjectim"].astype(np.int64) - 1
    master = design["masterordering"].ravel().astype(np.int64)

    pair_targets: dict[int, dict[str, np.ndarray]] = {}
    within_values: dict[int, dict[str, float]] = {}
    for subject in SUBJECTS:
        n_trials = 750 * SESSION_COUNTS[subject]
        sequence = subject_image_0based[subject - 1, master[:n_trials] - 1]
        split = np.load(
            args.prepared_dir / f"S{subject}_splits.npz"
        )
        test_ids = split["test_image_ids"].astype(np.int64)
        test_pairs = split["test_pair_trials"].astype(np.int64)
        responses = np.load(
            args.prepared_dir / f"S{subject}_responses_all_trials.npy",
            allow_pickle=True,
        ).item()
        pair_targets[subject] = {}
        within_values[subject] = {}
        for roi in ROIS:
            values = np.asarray(responses[roi], dtype=np.float64).reshape(-1)
            pair_target = values[test_pairs].mean(axis=1)
            third = []
            third_pair_target = []
            n_skipped = 0
            for image_id, pair in zip(test_ids, test_pairs):
                all_trials = np.flatnonzero(sequence == image_id)
                remainder = np.setdiff1d(all_trials, pair, assume_unique=False)
                if len(remainder) == 0:
                    n_skipped += 1
                    continue
                if len(remainder) > 1:
                    raise RuntimeError(
                        f"S{subject}/{roi}/{image_id}: expected at most one third "
                        f"presentation, found {len(remainder)}"
                    )
                third.append(values[int(remainder[0])])
                third_pair_target.append(
                    values[pair].mean()
                )
            pair_targets[subject][roi] = pair_target
            within_values[subject][roi] = float(
                pearsonr(
                    np.asarray(third_pair_target),
                    np.asarray(third),
                )[0]
            )
            if n_skipped:
                print(
                    f"S{subject}/{roi}: within NC uses "
                    f"{len(third)}/{len(test_ids)} images with a third presentation"
                )

    rows = []
    for roi in ROIS:
        matrix = np.stack(
            [pair_targets[subject][roi] for subject in SUBJECTS]
        )
        for subject_index, subject in enumerate(SUBJECTS):
            others = np.delete(matrix, subject_index, axis=0).mean(axis=0)
            rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "across_subject_nc": float(
                        pearsonr(matrix[subject_index], others)[0]
                    ),
                    "within_subject_nc": within_values[subject][roi],
                    "n_test_images": int(matrix.shape[1]),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(
        args.out_dir / "nsd_noise_ceiling_subject_values.csv",
        index=False,
    )
    summary = (
        frame.groupby("roi", as_index=False)
        .agg(
            across_subject_nc_mean=("across_subject_nc", "mean"),
            across_subject_nc_sd=("across_subject_nc", "std"),
            within_subject_nc_mean=("within_subject_nc", "mean"),
            within_subject_nc_sd=("within_subject_nc", "std"),
        )
        .sort_values("roi")
    )
    summary.to_csv(
        args.out_dir / "nsd_noise_ceiling_summary.csv",
        index=False,
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
