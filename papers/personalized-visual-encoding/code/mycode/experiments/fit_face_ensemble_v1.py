#!/usr/bin/env python3
"""Fit target-specific LAION face ensembles from eight NSD source models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr, ttest_ind
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from check_face_complete_v1 import assert_face_complete, load_face_status

NSD_SUBJECTS = list(range(1, 9))
LAION_SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["OFA", "FFA1", "FFA2"]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def source_checkpoint(project_root: Path, roi: str, subject: int) -> Path:
    override = os.environ.get("NSD_FACE_CHECKPOINT_ROOT")
    if override:
        root = Path(override)
    elif roi == "FFA1":
        root = project_root / "results/nsd_individual20k/checkpoints"
    else:
        root = project_root / "results/nsd_individual20k_face_rois/checkpoints"
    return (
        root
        / f"S{subject}"
        / roi
        / f"best_resnet50_{roi}_individual_linear.pth.tar"
    )


def build_source_model(source_dir: Path, device: torch.device):
    sys.path.insert(0, str(source_dir))
    from models import Encoder, FeatCore, SimpleLinear

    core = FeatCore(pretrained=False, finetune=True)
    readout = SimpleLinear(core(torch.randn(1, 3, 256, 256)).size()[1:], 1)
    return Encoder(core, readout).to(device)


@torch.inference_mode()
def predict_indices(
    model: torch.nn.Module,
    stimuli: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    predictions = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch = torch.from_numpy(
            np.asarray(stimuli[batch_indices], dtype=np.float32)
        ).to(device)
        batch = (batch / 255.0 - mean) / std
        predictions[start : start + len(batch)] = (
            model(batch).detach().cpu().numpy().ravel()
        )
    return predictions


def aggregate_responses(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    image_names = data["image_label"].astype(str)
    roi_names = data["roi_names"].astype(str)
    if set(roi_names) != set(ROIS):
        raise RuntimeError(f"{npz_path}: expected ROIs {ROIS}, found {list(roi_names)}")
    responses = data["responses"].astype(np.float64)
    unique_names, inverse = np.unique(image_names, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    aggregated = np.empty((len(unique_names), len(ROIS)), dtype=np.float64)
    for roi_idx, roi in enumerate(ROIS):
        source_idx = list(roi_names).index(roi)
        aggregated[:, roi_idx] = (
            np.bincount(inverse, weights=responses[:, source_idx]) / counts
        )
    return unique_names, aggregated, counts.astype(np.int64)


def cross_validated_correlation(
    x: np.ndarray,
    y: np.ndarray,
    folds: int,
    seed: int,
) -> tuple[float, float]:
    kfold = KFold(n_splits=folds, shuffle=True, random_state=seed)
    prediction = np.empty_like(y, dtype=np.float64)
    for train_idx, test_idx in kfold.split(x):
        model = LinearRegression()
        model.fit(x[train_idx], y[train_idx])
        prediction[test_idx] = model.predict(x[test_idx])
    r = float(pearsonr(prediction, y)[0])
    residual = y - prediction
    r2 = float(1.0 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2))
    return r, r2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(
            os.environ.get(
                "REVISION_PROJECT", Path(__file__).resolve().parents[3]
            )
        ),
    )
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-size", type=int, default=560)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--laion-subjects",
        nargs="+",
        choices=LAION_SUBJECTS,
        default=LAION_SUBJECTS,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home()
        / "projects/revision"
        / "results"
        / "laion_voxelz_v1"
        / "face"
        / "nsd_to_laion_face_ensemble",
    )
    args = parser.parse_args()
    laion_subjects = list(args.laion_subjects)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "source_predictions").mkdir(exist_ok=True)
    (args.output_dir / "fits").mkdir(exist_ok=True)

    root = args.project_root
    assert_face_complete(load_face_status(args.analysis_units))
    response_dir = args.response_dir or (
        root / "data/laion_voxelz_v1/face/all_nc20/face/roi_responses"
    )
    laion_root = Path("/nfs/z1/zhenlab/LAION-fMRI")
    metadata = pd.read_csv(laion_root / "stimuli/task-images_metadata.csv")
    metadata = metadata.set_index("image_name", drop=False)
    stimulus_index = {
        name: idx for idx, name in enumerate(metadata["image_name"].astype(str))
    }
    stimuli = np.load(root / "data/laion/stimuli_227.npy", mmap_mode="r")
    selected_manifest = pd.read_csv(root / "face_candidate_manifest.csv")

    selected_by_subject = {
        subject: set(
            selected_manifest.loc[
                selected_manifest["subject"].eq(subject), "image_name"
            ].astype(str)
        )
        for subject in laion_subjects
    }
    selected_category = {
        subject: {
            str(row.image_name): str(row.category)
            for row in selected_manifest.loc[
                selected_manifest["subject"].eq(subject)
            ].itertuples()
        }
        for subject in laion_subjects
    }
    calibration_by_subject: dict[str, np.ndarray] = {}
    targets_by_subject: dict[str, np.ndarray] = {}
    counts_by_subject: dict[str, np.ndarray] = {}
    selected_rows_by_subject: dict[str, np.ndarray] = {}

    for subject in laion_subjects:
        image_names, targets, counts = aggregate_responses(
            response_dir / f"{subject}.npz"
        )
        if not np.isfinite(targets).all():
            raise RuntimeError(f"{subject}: non-finite face-ROI responses")
        selected = selected_by_subject[subject]
        missing = sorted(selected - set(image_names))
        if missing:
            raise RuntimeError(f"{subject}: {len(missing)} selected images absent")
        is_laion = np.array(
            [metadata.loc[name, "dataset"] == "LAION" for name in image_names]
        )
        is_selected = np.array([name in selected for name in image_names])
        eligible = np.flatnonzero(is_laion & ~is_selected)
        if len(eligible) < args.calibration_size:
            raise RuntimeError(
                f"{subject}: only {len(eligible)} eligible calibration images"
            )
        seed = args.seed + 1000 + int(subject.split("-")[1])
        calibration_rows = np.sort(
            np.random.default_rng(seed).choice(
                eligible,
                args.calibration_size,
                replace=False,
            )
        )
        selected_rows = np.flatnonzero(is_selected)
        calibration_by_subject[subject] = image_names[calibration_rows]
        targets_by_subject[subject] = targets[calibration_rows]
        counts_by_subject[subject] = counts[calibration_rows]
        selected_rows_by_subject[subject] = selected_rows
        log(
            f"{subject}: calibration={len(calibration_rows)} "
            f"selected_faces={len(selected_rows)} "
            f"mean_repeats={counts[calibration_rows].mean():.2f}"
        )

    all_names = set()
    for subject in laion_subjects:
        all_names.update(calibration_by_subject[subject])
        image_names, _, _ = aggregate_responses(
            response_dir / f"{subject}.npz"
        )
        all_names.update(image_names[selected_rows_by_subject[subject]])
    union_names = np.array(sorted(all_names), dtype=object)
    union_indices = np.array([stimulus_index[str(name)] for name in union_names])
    union_position = {str(name): idx for idx, name in enumerate(union_names)}
    log(f"unique source-prediction images: {len(union_names)}")
    source_stimuli = np.ascontiguousarray(
        stimuli[union_indices],
        dtype=np.uint8,
    )
    source_rows = np.arange(len(union_names), dtype=np.int64)

    source_predictions = np.empty(
        (len(union_names), len(NSD_SUBJECTS), len(ROIS)),
        dtype=np.float32,
    )
    device = torch.device(args.device)
    source_dir = root / "code/source_code"
    for roi_idx, roi in enumerate(ROIS):
        for source_idx, source_subject in enumerate(NSD_SUBJECTS):
            checkpoint = source_checkpoint(root, roi, source_subject)
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            model = build_source_model(source_dir, device)
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(state["state_dict"], strict=True)
            model.eval()
            started = time.monotonic()
            source_predictions[:, source_idx, roi_idx] = predict_indices(
                model,
                source_stimuli,
                source_rows,
                device,
                args.batch_size,
            )
            log(
                f"source S{source_subject}/{roi}: "
                f"{time.monotonic() - started:.1f}s"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    np.savez_compressed(
        args.output_dir / "source_predictions/source_predictions.npz",
        image_names=union_names,
        source_subjects=np.asarray(NSD_SUBJECTS),
        roi_names=np.asarray(ROIS),
        predictions=source_predictions,
    )

    summary_rows = []
    for subject in laion_subjects:
        calibration_positions = np.array(
            [union_position[str(name)] for name in calibration_by_subject[subject]]
        )
        image_names, heldout_targets, _ = aggregate_responses(
            response_dir / f"{subject}.npz"
        )
        heldout_rows = selected_rows_by_subject[subject]
        heldout_positions = np.array(
            [union_position[str(name)] for name in image_names[heldout_rows]]
        )
        coefficients = np.empty((len(ROIS), len(NSD_SUBJECTS)), dtype=np.float64)
        intercepts = np.empty(len(ROIS), dtype=np.float64)
        for roi_idx, roi in enumerate(ROIS):
            x_cal = source_predictions[calibration_positions, :, roi_idx]
            y_cal = targets_by_subject[subject][:, roi_idx]
            regressor = LinearRegression()
            regressor.fit(x_cal, y_cal)
            coefficients[roi_idx] = regressor.coef_
            intercepts[roi_idx] = regressor.intercept_

            cv_r, cv_r2 = cross_validated_correlation(
                x_cal,
                y_cal,
                args.cv_folds,
                args.seed + 1000 + int(subject.split("-")[1]),
            )
            x_face = source_predictions[heldout_positions, :, roi_idx]
            y_face = heldout_targets[heldout_rows, roi_idx]
            face_prediction = regressor.predict(x_face)
            face_r = float(pearsonr(face_prediction, y_face)[0])
            categories = np.array(
                [
                    selected_category[subject][str(name)]
                    for name in image_names[heldout_rows]
                ]
            )
            animal_mask = categories == "animal_face"
            human_mask = categories == "human_face"
            true_t = float(
                ttest_ind(
                    y_face[animal_mask],
                    y_face[human_mask],
                    equal_var=False,
                ).statistic
            )
            predicted_difference = float(
                face_prediction[animal_mask].mean()
                - face_prediction[human_mask].mean()
            )
            animal_values = face_prediction[animal_mask]
            human_values = face_prediction[human_mask]
            pooled_sd = float(
                np.sqrt(
                    (
                        (len(animal_values) - 1) * animal_values.var(ddof=1)
                        + (len(human_values) - 1) * human_values.var(ddof=1)
                    )
                    / (len(animal_values) + len(human_values) - 2)
                )
            )
            predicted_d = (
                predicted_difference / pooled_sd
                if pooled_sd > 0 and np.isfinite(pooled_sd)
                else np.nan
            )
            summary_rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "n_calibration": len(y_cal),
                    "n_heldout_face": len(y_face),
                    "cv_r": cv_r,
                    "cv_r2": cv_r2,
                    "heldout_face_r": face_r,
                    "n_animal": int(animal_mask.sum()),
                    "n_human": int(human_mask.sum()),
                    "true_animal_minus_human_t": true_t,
                    "predicted_animal_minus_human": predicted_difference,
                    "predicted_animal_minus_human_d": float(predicted_d),
                    "intercept": float(regressor.intercept_),
                }
            )
            log(
                f"{subject}/{roi}: cv_r={cv_r:.3f}, face_r={face_r:.3f}"
            )
        np.savez_compressed(
            args.output_dir / f"fits/{subject}_face_ensemble.npz",
            roi_names=np.asarray(ROIS),
            source_subjects=np.asarray(NSD_SUBJECTS),
            coefficients=coefficients,
            intercepts=intercepts,
            calibration_images=calibration_by_subject[subject].astype(object),
            heldout_face_images=image_names[heldout_rows].astype(object),
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "subject_roi_summary.csv", index=False)
    summary.groupby("roi", as_index=False).agg(
        n_subjects=("subject", "size"),
        cv_r_mean=("cv_r", "mean"),
        cv_r_sd=("cv_r", "std"),
        face_r_mean=("heldout_face_r", "mean"),
        face_r_sd=("heldout_face_r", "std"),
    ).to_csv(args.output_dir / "roi_summary.csv", index=False)
    preference_pearson = pearsonr(
        summary["true_animal_minus_human_t"],
        summary["predicted_animal_minus_human_d"],
    )
    preference_spearman = spearmanr(
        summary["true_animal_minus_human_t"],
        summary["predicted_animal_minus_human_d"],
    )
    preference = pd.DataFrame(
        [
            {
                "n_subject_roi": len(summary),
                "pearson_r": float(preference_pearson.statistic),
                "pearson_p": float(preference_pearson.pvalue),
                "spearman_r": float(preference_spearman.statistic),
                "spearman_p": float(preference_spearman.pvalue),
            }
        ]
    )
    preference.to_csv(
        args.output_dir / "stage0_preference_concordance.csv",
        index=False,
    )
    metadata_out = {
        "source_dataset": "NSD",
        "target_dataset": "LAION-fMRI",
        "nsd_source_subjects": NSD_SUBJECTS,
        "laion_target_subjects": laion_subjects,
        "rois": ROIS,
        "calibration_size": args.calibration_size,
        "calibration_source": "subject-owned non-heldout LAION images",
        "heldout_faces_excluded_from_calibration": True,
        "analysis_units": str(args.analysis_units),
        "aggregation": "mean response per unique image before fitting",
        "source_checkpoint_roots": {
            "FFA1": str(source_checkpoint(root, "FFA1", 1).parents[2]),
            "OFA_FFA2": str(
                source_checkpoint(root, "OFA", 1).parents[2]
            ),
        },
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata_out, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(preference.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
