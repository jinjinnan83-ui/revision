#!/usr/bin/env python3
"""Compute session-normalized animal-vs-human t values for face ROIs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from check_face_complete_v1 import assert_face_complete, load_face_status


SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["OFA", "FFA1", "FFA2"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--already-normalized", action="store_true")
    args = parser.parse_args()
    root = Path(
        os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
    )
    response_dir = args.response_dir or (
        root / "data/laion_voxelz_v1/face/all_nc20/face/roi_responses"
    )
    assert_face_complete(load_face_status(args.analysis_units))
    manifest = pd.read_csv(root / "face_candidate_manifest.csv")
    rows = []
    for subject in SUBJECTS:
        selected = manifest.loc[manifest["subject"].eq(subject)]
        selected_names = set(selected["image_name"].astype(str))
        category = {
            str(row.image_name): str(row.category)
            for row in selected.itertuples()
        }
        data = np.load(
            response_dir / f"{subject}.npz",
            allow_pickle=True,
        )
        responses = data["responses"].astype(np.float64)
        image_names = data["image_label"].astype(str)
        sessions = data["session"].astype(str)
        roi_names = data["roi_names"].astype(str).tolist()
        for roi in ROIS:
            roi_idx = roi_names.index(roi)
            normalized = np.empty(len(responses), dtype=np.float64)
            for session in np.unique(sessions):
                session_mask = sessions == session
                if session_mask.sum() < 2:
                    raise RuntimeError(
                        f"{subject}/{roi}/{session}: too few session trials"
                    )
                if args.already_normalized:
                    mean, std = 0.0, 1.0
                else:
                    mean = float(responses[session_mask, roi_idx].mean())
                    std = float(responses[session_mask, roi_idx].std(ddof=0))
                if not np.isfinite(std) or std == 0:
                    raise RuntimeError(
                        f"{subject}/{roi}/{session}: invalid normalization SD"
                    )
                normalized[session_mask] = (
                    responses[session_mask, roi_idx] - mean
                ) / std

            unique_names, inverse = np.unique(image_names, return_inverse=True)
            counts = np.bincount(inverse)
            image_means = (
                np.bincount(inverse, weights=normalized) / counts
            )
            relevant = np.array([name in selected_names for name in unique_names])
            relevant_names = unique_names[relevant]
            values = image_means[relevant]
            categories = np.array([category[str(name)] for name in relevant_names])
            animal = values[categories == "animal_face"]
            human = values[categories == "human_face"]
            result = ttest_ind(animal, human, equal_var=False)
            rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "true_animal_minus_human_t_session_z": float(result.statistic),
                    "n_animal": len(animal),
                    "n_human": len(human),
                    "mean_animal_session_z": float(animal.mean()),
                    "mean_human_session_z": float(human.mean()),
                }
            )

    output = pd.DataFrame(rows)
    output_path = args.output or (
        root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble/real_t_session_z.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(output.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
