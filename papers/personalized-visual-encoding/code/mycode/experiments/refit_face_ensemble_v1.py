#!/usr/bin/env python3
"""Refit face ensembles from stored source predictions using session-z targets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_ind
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from check_face_complete_v1 import assert_face_complete, load_face_status

SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["OFA", "FFA1", "FFA2"]
SOURCES = list(range(1, 9))


def aggregate_session_z(
    npz_path: Path,
    excluded_images: set[str] | None = None,
    already_normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    data = np.load(npz_path, allow_pickle=True)
    names = data["image_label"].astype(str)
    sessions = data["session"].astype(str)
    roi_names = data["roi_names"].astype(str).tolist()
    responses = data["responses"].astype(np.float64)
    excluded_trials = np.zeros(len(names), dtype=bool)
    if excluded_images:
        excluded_trials = np.isin(names, np.asarray(sorted(excluded_images)))

    if already_normalized:
        unique_names, inverse = np.unique(names, return_inverse=True)
        counts = np.bincount(inverse)
        aggregated = np.empty(
            (len(unique_names), responses.shape[1]),
            dtype=np.float64,
        )
        for roi_idx in range(responses.shape[1]):
            aggregated[:, roi_idx] = (
                np.bincount(
                    inverse,
                    weights=responses[:, roi_idx],
                )
                / counts
            )
        return (
            unique_names,
            aggregated,
            counts,
            pd.DataFrame(),
        )
    normalized = np.empty_like(responses)
    normalization_rows = []
    for roi_idx, roi in enumerate(ROIS):
        src_idx = roi_names.index(roi)
        for session in np.unique(sessions):
            session_mask = sessions == session
            normalization_mask = session_mask & ~excluded_trials
            if normalization_mask.sum() < 2:
                raise RuntimeError(
                    f"{npz_path}:{roi}:{session} too few normalization trials"
                )
            mean = responses[normalization_mask, src_idx].mean()
            std = responses[normalization_mask, src_idx].std(ddof=0)
            if not np.isfinite(std) or std == 0:
                raise RuntimeError(f"{npz_path}:{roi}:{session} invalid SD")
            normalized[session_mask, roi_idx] = (
                responses[session_mask, src_idx] - mean
            ) / std
            z = normalized[session_mask, roi_idx]
            normalization_rows.append(
                {
                    "subject": npz_path.stem,
                    "roi": roi,
                    "session": str(session),
                    "n_session_trials": int(session_mask.sum()),
                    "n_normalization_trials": int(normalization_mask.sum()),
                    "n_excluded_trials": int(
                        (session_mask & excluded_trials).sum()
                    ),
                    "raw_mean": float(mean),
                    "raw_std": float(std),
                    "normalized_mean": float(z.mean()),
                    "normalized_std": float(z.std(ddof=0)),
                }
            )

    unique_names, inverse = np.unique(names, return_inverse=True)
    counts = np.bincount(inverse)
    aggregated = np.empty((len(unique_names), len(ROIS)), dtype=np.float64)
    for roi_idx in range(len(ROIS)):
        aggregated[:, roi_idx] = (
            np.bincount(inverse, weights=normalized[:, roi_idx]) / counts
        )
    return unique_names, aggregated, counts, pd.DataFrame(normalization_rows)


def cv_corr(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    prediction = np.empty_like(y)
    for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
        prediction[test] = LinearRegression().fit(x[train], y[train]).predict(x[test])
    return float(pearsonr(prediction, y)[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--normalization-mode",
        choices=["all", "nonholdout_faces"],
        default="all",
        help=(
            "Fit session mean/SD on all trials or exclude selected "
            "human/animal-face trials from fitting."
        ),
    )
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--already-normalized", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "results"
        / "laion_voxelz_v1"
        / "face"
        / "nsd_to_laion_face_ensemble_session_z_nonholdout_norm",
    )
    args = parser.parse_args()

    root = Path(
        os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
    )
    assert_face_complete(load_face_status(args.analysis_units))
    raw_root = args.source_root or (
        root / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble"
    )
    out = args.output_dir
    (out / "fits").mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(
        "/nfs/z1/zhenlab/LAION-fMRI/stimuli/task-images_metadata.csv"
    ).set_index("image_name", drop=False)
    manifest = pd.read_csv(root / "face_candidate_manifest.csv")
    source = np.load(raw_root / "source_predictions/source_predictions.npz", allow_pickle=True)
    source_names = source["image_names"].astype(str)
    source_pos = {name: i for i, name in enumerate(source_names)}
    source_predictions = source["predictions"]

    summary = []
    for subject in SUBJECTS:
        selected = manifest.loc[manifest.subject.eq(subject)]
        selected_names = set(selected.image_name.astype(str))
        category = dict(zip(selected.image_name.astype(str), selected.category.astype(str)))
        response_dir = args.response_dir or (
            root / "data/laion_voxelz_v1/face/all_nc20/face/roi_responses"
        )
        raw = np.load(
            response_dir / f"{subject}.npz",
            allow_pickle=True,
        )
        raw_names = raw["image_label"].astype(str)
        raw_unique = np.unique(raw_names)
        eligible_names = np.array(
            [
                name
                for name in raw_unique
                if metadata.loc[name, "dataset"] == "LAION"
                and name not in selected_names
            ],
            dtype=object,
        )
        rng = np.random.default_rng(1000 + int(subject.split("-")[1]))
        calibration_names = set(
            rng.choice(eligible_names, 560, replace=False).astype(str)
        )
        names, responses, counts, normalization_stats = aggregate_session_z(
            response_dir / f"{subject}.npz",
            excluded_images=(
                selected_names
                if (args.normalization_mode == "nonholdout_faces"
                    and not args.already_normalized)
                else None
            ),
            already_normalized=args.already_normalized,
        )
        if not normalization_stats.empty:
            normalization_stats.to_csv(
                out / f"{subject}_session_normalization_statistics.csv",
                index=False,
            )
        names = np.asarray(names, dtype=str).reshape(-1)
        is_selected = np.array(
            [str(name) in selected_names for name in names],
            dtype=bool,
        )
        calibration = np.flatnonzero(
            np.array(
                [str(name) in calibration_names for name in names],
                dtype=bool,
            )
        )
        heldout = np.flatnonzero(is_selected)

        coefficients = np.empty((3, 8))
        intercepts = np.empty(3)
        for roi_idx, roi in enumerate(ROIS):
            cal_pos = np.asarray(
                [source_pos[str(name)] for name in names[calibration]],
                dtype=np.int64,
            )
            face_pos = np.asarray(
                [source_pos[str(name)] for name in names[heldout]],
                dtype=np.int64,
            )
            x_cal = source_predictions[cal_pos, :, roi_idx]
            x_face = source_predictions[face_pos, :, roi_idx]
            y_cal = responses[calibration, roi_idx]
            y_face = responses[heldout, roi_idx]
            fitted = LinearRegression().fit(x_cal, y_cal)
            coefficients[roi_idx] = fitted.coef_
            intercepts[roi_idx] = fitted.intercept_
            predicted = fitted.predict(x_face)
            cats = np.asarray(
                [category[str(name)] for name in names[heldout]],
                dtype=str,
            )
            animal = cats == "animal_face"
            human = cats == "human_face"
            true_t = float(ttest_ind(y_face[animal], y_face[human], equal_var=False).statistic)
            pred_a = predicted[animal]
            pred_h = predicted[human]
            pooled = np.sqrt(
                ((len(pred_a) - 1) * pred_a.var(ddof=1) + (len(pred_h) - 1) * pred_h.var(ddof=1))
                / (len(pred_a) + len(pred_h) - 2)
            )
            pred_d = float((pred_a.mean() - pred_h.mean()) / pooled)
            summary.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "cv_r": cv_corr(x_cal, y_cal, 1000 + int(subject.split("-")[1])),
                    "true_animal_minus_human_t_session_z": true_t,
                    "predicted_animal_minus_human_d": pred_d,
                    "n_animal": int(animal.sum()),
                    "n_human": int(human.sum()),
                }
            )
        np.savez_compressed(
            out / f"fits/{subject}_face_ensemble.npz",
            roi_names=np.asarray(ROIS),
            source_subjects=np.asarray(SOURCES),
            coefficients=coefficients,
            intercepts=intercepts,
            calibration_images=names[calibration].astype(object),
            heldout_face_images=names[heldout].astype(object),
        )

    frame = pd.DataFrame(summary)
    frame.to_csv(out / "subject_roi_summary.csv", index=False)
    p = pearsonr(
        frame.true_animal_minus_human_t_session_z,
        frame.predicted_animal_minus_human_d,
    )
    s = spearmanr(
        frame.true_animal_minus_human_t_session_z,
        frame.predicted_animal_minus_human_d,
    )
    pd.DataFrame(
        [{
            "n": len(frame),
            "pearson_r": p.statistic,
            "pearson_p": p.pvalue,
            "spearman_rho": s.statistic,
            "spearman_p": s.pvalue,
        }]
    ).to_csv(out / "stage0_preference_concordance.csv", index=False)
    (out / "run_metadata.json").write_text(
        json.dumps(
            {
                "normalization": "per subject x ROI x session z-score",
                "normalization_trials": (
                    "all trials in each session, before image-level aggregation"
                    if args.normalization_mode == "all"
                    else (
                        "non-heldout-face trials in each session; selected "
                        "human/animal-face trials then transformed with those "
                        "parameters"
                    )
                ),
                "normalization_mode": args.normalization_mode,
                "analysis_units": str(args.analysis_units),
                "calibration_size": 560,
                "heldout_faces_excluded": True,
                "ols_target": (
                    "session-normalized trial betas, averaged across repeated "
                    "presentations of each image"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(frame.to_string(index=False))
    print(p)
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
