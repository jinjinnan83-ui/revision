#!/usr/bin/env python3
"""Fit LAION-fMRI linear ensembles using NSD individual-20K models as sources.

This is a cross-dataset transfer analysis:

    LAION image -> each of eight NSD individual-20K encoders -> source prediction
    target LAION participant response ~ OLS(source predictions)

The NSD checkpoints are only used for inference. No NSD model is retrained on
LAION, and no LAION participant-specific encoder is used as a source model.
The fitted coefficients are calibrated on small subsets of the target LAION
participant's training observations and evaluated on the fixed shared-image
test set used by the existing LAION analyses.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import analysis_units, status_tables
from training_utils import atomic_write_json, load_json, sha256_file


NSD_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8]
LAION_SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["V1v", "FFA1", "EBA", "PPA"]
DEFAULT_SIZES = [10, 50, 100, 200, 300, 500, 800]
TRANSFER_STATUS_FIELDS = ("subject", "roi", "status", "reason")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def instantiate_model(source_dir: Path, device: torch.device):
    sys.path.insert(0, str(source_dir))
    from models import Encoder, FeatCore, SimpleLinear

    core = FeatCore(pretrained=True, finetune=True)
    readout = SimpleLinear(
        core(torch.randn(1, 3, 256, 256)).size()[1:],
        1,
    )
    return Encoder(core, readout).to(device)


def load_individual_model(checkpoint: Path, source_dir: Path, device: torch.device):
    model = instantiate_model(source_dir, device)
    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def predict_all_images(
    model,
    stimuli: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = np.empty(len(stimuli), dtype=np.float32)
    for start in range(0, len(stimuli), batch_size):
        stop = min(start + batch_size, len(stimuli))
        batch = torch.from_numpy(
            np.asarray(stimuli[start:stop], dtype=np.float32)
        ).to(device)
        batch = (batch / 255.0 - mean) / std
        out[start:stop] = model(batch).cpu().numpy().ravel()
    return out


def generate_source_predictions(
    stimuli: np.ndarray,
    checkpoint_root: Path,
    source_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    nsd_subjects: list[int],
    rois: list[str],
    overwrite_predictions: bool = False,
) -> Path:
    prediction_dir.mkdir(parents=True, exist_ok=True)

    for roi in rois:
        for source_subject in nsd_subjects:
            output_path = prediction_dir / f"S{source_subject}_{roi}.npy"
            checkpoint = (
                checkpoint_root
                / f"S{source_subject}"
                / roi
                / f"best_resnet50_{roi}_individual_linear.pth.tar"
            )
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            checkpoint_sha256 = sha256_file(checkpoint)
            metadata_path = prediction_dir / f"S{source_subject}_{roi}.json"
            if (
                output_path.exists()
                and metadata_path.exists()
                and not overwrite_predictions
            ):
                metadata = load_json(metadata_path)
                valid = (
                    metadata.get("checkpoint_sha256") == checkpoint_sha256
                    and metadata.get("prediction_sha256") == sha256_file(output_path)
                    and metadata.get("n_images") == len(stimuli)
                )
                if valid:
                    log(f"skip verified {output_path.name}")
                    continue
                raise RuntimeError(
                    f"Stale source prediction {output_path}. "
                    "Rerun with --overwrite-predictions."
                )
            if output_path.exists() and not overwrite_predictions:
                raise RuntimeError(
                    f"Prediction exists without verified metadata: {output_path}. "
                    "Rerun with --overwrite-predictions."
                )

            log(f"predicting source S{source_subject}/{roi}")
            started = time.monotonic()
            model = load_individual_model(checkpoint, source_dir, device)
            predictions = predict_all_images(model, stimuli, device)
            if not np.isfinite(predictions).all():
                raise RuntimeError(
                    f"Non-finite source prediction for S{source_subject}/{roi}"
                )
            temporary = output_path.with_name(output_path.name + ".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, predictions)
            temporary.replace(output_path)
            atomic_write_json(
                metadata_path,
                {
                    "source_subject": source_subject,
                    "roi": roi,
                    "checkpoint_path": str(checkpoint.resolve()),
                    "checkpoint_sha256": checkpoint_sha256,
                    "prediction_path": str(output_path.resolve()),
                    "prediction_sha256": sha256_file(output_path),
                    "n_images": int(len(predictions)),
                    "stimuli_shape": list(stimuli.shape),
                },
            )
            del model
            torch.cuda.empty_cache()
            log(
                f"finished S{source_subject}/{roi}: "
                f"mean={predictions.mean():.4f}, "
                f"sd={predictions.std():.4f}, "
                f"{time.monotonic() - started:.1f}s"
            )

    return prediction_dir


def load_source_tensor(
    prediction_dir: Path,
    checkpoint_root: Path,
    nsd_subjects: list[int],
    rois: list[str],
) -> np.ndarray:
    arrays = []
    for roi in rois:
        roi_arrays = []
        for source_subject in nsd_subjects:
            prediction_path = (
                prediction_dir / f"S{source_subject}_{roi}.npy"
            )
            metadata_path = prediction_dir / f"S{source_subject}_{roi}.json"
            if not prediction_path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError(
                    f"Missing verified source prediction: {prediction_path}"
                )
            metadata = load_json(metadata_path)
            checkpoint = (
                checkpoint_root
                / f"S{source_subject}"
                / roi
                / f"best_resnet50_{roi}_individual_linear.pth.tar"
            )
            if metadata["checkpoint_sha256"] != sha256_file(checkpoint):
                raise RuntimeError(
                    f"{prediction_path}: source checkpoint changed"
                )
            if metadata["prediction_sha256"] != sha256_file(prediction_path):
                raise RuntimeError(
                    f"{prediction_path}: prediction checksum mismatch"
                )
            values = np.load(prediction_path)
            if values.shape != (int(metadata["n_images"]),):
                raise RuntimeError(
                    f"{prediction_path}: expected shape "
                    f"{(int(metadata['n_images']),)}, found {values.shape}"
                )
            if not np.isfinite(values).all():
                raise RuntimeError(f"{prediction_path}: non-finite values")
            roi_arrays.append(values)
        arrays.append(np.stack(roi_arrays, axis=1))
    return np.stack(arrays, axis=2).astype(np.float32, copy=False)


def fit_targets(
    source_predictions: np.ndarray,
    laion_data_dir: Path,
    response_dir: Path | None,
    output_dir: Path,
    nsd_subjects: list[int],
    laion_subjects: list[str],
    rois: list[str],
    sizes: list[int],
    repeats: int,
    seed: int,
    status_by_target: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from exp_scratch_model import build_data

    fit_root = output_dir / "fits"
    fit_root.mkdir(parents=True, exist_ok=True)
    subject_rows: list[dict] = []
    repeat_rows: list[dict] = []
    status_rows: list[dict] = []

    for subject in laion_subjects:
        for roi_idx, roi in enumerate(rois):
            status_row = status_by_target.get((subject, f"main:{roi}"))
            if status_by_target and status_row is None:
                raise RuntimeError(
                    f"analysis_units is missing {subject}/main:{roi}"
                )
            if status_row is not None and status_row["analysis_status"] != "eligible":
                status_rows.append(
                    {
                        "subject": subject,
                        "roi": roi,
                        "status": "target_unavailable",
                        "reason": status_row["analysis_status"],
                    }
                )
                continue
            data = build_data(
                subject,
                roi,
                n_val=500,
                seed=seed,
                response_dir=response_dir,
            )
            train_image_indices = data["train_img"].astype(np.int64)
            test_image_indices = data["test_img"].astype(np.int64)
            y_train = np.asarray(data["train_y"], dtype=np.float64)
            y_test = np.asarray(data["test_y"], dtype=np.float64)

            x_all = source_predictions[:, :, roi_idx]
            x_train = x_all[train_image_indices]
            x_test = x_all[test_image_indices]
            if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
                raise RuntimeError(f"Non-finite source prediction for {subject}/{roi}")

            average_prediction = x_test.mean(axis=1)
            average_r = float(pearsonr(average_prediction, y_test)[0])
            subject_rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "model": "average_nsd_sources",
                    "train_size": 0,
                    "n_sources": len(nsd_subjects),
                    "r_mean": average_r,
                    "r_sd": 0.0,
                    "r_min": average_r,
                    "r_max": average_r,
                    "n_repeats": 1,
                }
            )
            np.savez_compressed(
                fit_root / f"{subject}_{roi}_average.npz",
                test_true=y_test,
                test_img=test_image_indices,
                pred=average_prediction,
                source_subjects=np.asarray(nsd_subjects),
                roi=roi,
                subject=subject,
                train_size=0,
            )

            for train_size in sizes:
                if train_size > len(y_train):
                    log(
                        f"skip {subject}/{roi} size={train_size}: "
                        f"only {len(y_train)} target rows"
                    )
                    continue

                accuracies = np.empty(repeats, dtype=np.float64)
                predictions = np.empty((repeats, len(y_test)), dtype=np.float32)
                parameters = np.empty((repeats, len(nsd_subjects) + 1), dtype=np.float64)
                selected_rows = np.empty((repeats, train_size), dtype=np.int64)
                random_seeds = np.empty(repeats, dtype=np.int64)

                for repeat in range(repeats):
                    random_seed = seed + 7 if repeat == 0 else 1000 + repeat
                    rng = np.random.default_rng(random_seed)
                    selected = np.sort(rng.choice(len(y_train), train_size, replace=False))
                    regressor = LinearRegression()
                    regressor.fit(x_train[selected], y_train[selected])
                    prediction = regressor.predict(x_test)
                    predictions[repeat] = prediction
                    parameters[repeat, :-1] = regressor.coef_
                    parameters[repeat, -1] = regressor.intercept_
                    accuracies[repeat] = pearsonr(prediction, y_test)[0]
                    selected_rows[repeat] = selected
                    random_seeds[repeat] = random_seed
                    repeat_rows.append(
                        {
                            "subject": subject,
                            "roi": roi,
                            "model": "linear_nsd_sources",
                            "train_size": train_size,
                            "repeat": repeat,
                            "random_seed": random_seed,
                            "n_sources": len(nsd_subjects),
                            "r": float(accuracies[repeat]),
                        }
                    )

                subject_rows.append(
                    {
                        "subject": subject,
                        "roi": roi,
                        "model": "linear_nsd_sources",
                        "train_size": train_size,
                        "n_sources": len(nsd_subjects),
                        "r_mean": float(accuracies.mean()),
                        "r_sd": float(accuracies.std(ddof=1)) if repeats > 1 else 0.0,
                        "r_min": float(accuracies.min()),
                        "r_max": float(accuracies.max()),
                        "n_repeats": repeats,
                    }
                )
                np.savez_compressed(
                    fit_root / f"{subject}_{roi}_linear_{train_size}.npz",
                    test_true=y_test,
                    test_img=test_image_indices,
                    pred=predictions,
                    acc=accuracies,
                    params=parameters,
                    selected_train_rows=selected_rows,
                    random_seeds=random_seeds,
                    source_subjects=np.asarray(nsd_subjects),
                    roi=roi,
                    subject=subject,
                    train_size=train_size,
                )

            log(f"finished target {subject}/{roi}")

    subject_frame = pd.DataFrame(subject_rows)
    repeat_frame = pd.DataFrame(repeat_rows)
    status_tables.write_csv(
        output_dir / "transfer_status.csv",
        status_rows,
        TRANSFER_STATUS_FIELDS,
    )
    subject_frame.to_csv(output_dir / "subject_summary.csv", index=False)
    repeat_frame.to_csv(output_dir / "repeat_results.csv", index=False)

    roi_summary = (
        subject_frame.groupby(["roi", "model", "train_size"], as_index=False)
        .agg(
            r_mean=("r_mean", "mean"),
            r_sd=("r_mean", "std"),
            n_subjects=("subject", "nunique"),
        )
        .sort_values(["model", "train_size", "roi"])
    )
    roi_summary.to_csv(output_dir / "roi_summary.csv", index=False)
    return subject_frame, repeat_frame


def write_run_metadata(
    output_dir: Path,
    args,
    stimuli_shape: tuple[int, ...],
) -> None:
    metadata = {
        "analysis": "NSD individual-20K sources to LAION target linear ensemble",
        "nsd_subjects": args.nsd_subjects,
        "laion_subjects": args.laion_subjects,
        "rois": args.rois,
        "train_sizes": args.sizes,
        "repeats": args.repeats,
        "seed": args.seed,
        "stimuli_shape": list(stimuli_shape),
        "checkpoint_root": str(args.checkpoint_root),
        "laion_data_dir": str(args.laion_data_dir),
        "notes": [
            "Source models were trained on NSD only.",
            "Linear ensemble coefficients were fitted on LAION target rows.",
            "The target participant's own LAION individual model was not used as a source.",
            "The test set and two-presentation averaging match build_data().",
            "repeat=0 uses seed+7; later repeats use 1000+repeat.",
        ],
    }
    with (output_dir / "run_metadata.json").open("w") as stream:
        json.dump(metadata, stream, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--nsd-subjects", type=int, nargs="+", default=NSD_SUBJECTS)
    parser.add_argument("--laion-subjects", nargs="+", default=LAION_SUBJECTS)
    parser.add_argument("--rois", nargs="+", choices=ROIS, default=ROIS)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--response-dir",
        type=Path,
        default=None,
        help="Optional LAION response directory, e.g. session-z responses.",
    )
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=None,
        help="Optional existing source-prediction directory to reuse.",
    )
    parser.add_argument(
        "--prediction-only",
        action="store_true",
        help="Generate source predictions without fitting target ensembles.",
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Fit target ensembles from existing source predictions.",
    )
    parser.add_argument(
        "--overwrite-predictions",
        action="store_true",
        help="Recompute source-prediction caches even when they exist.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects" / "revision",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "results"
        / "nsd_individual20k"
        / "checkpoints",
    )
    parser.add_argument(
        "--laion-data-dir",
        type=Path,
        default=Path.home() / "projects" / "revision" / "data" / "laion",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "results"
        / "nsd_to_laion_ensemble",
    )
    args = parser.parse_args()
    if args.prediction_only and args.fit_only:
        raise ValueError("--prediction-only and --fit-only are mutually exclusive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.repeats < 2:
        raise ValueError("Use at least two repeats to estimate fitted-weight variability")

    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    source_dir = args.project_root / "code" / "source_code"
    stimuli_path = args.laion_data_dir / "stimuli_227.npy"
    stimuli = np.load(stimuli_path, mmap_mode="r")
    if stimuli.shape[1:] != (3, 227, 227):
        raise ValueError(f"Unexpected stimulus shape: {stimuli.shape}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.prediction_only:
        write_run_metadata(args.output_dir, args, stimuli.shape)
    log(
        f"loaded {len(stimuli)} LAION images; "
        f"{len(args.nsd_subjects)} NSD sources; {len(args.rois)} ROIs"
    )
    prediction_dir = (
        args.prediction_dir
        if args.prediction_dir is not None
        else args.output_dir / "source_predictions"
    )
    if not args.fit_only:
        generate_source_predictions(
            stimuli=stimuli,
            checkpoint_root=args.checkpoint_root,
            source_dir=source_dir,
            prediction_dir=prediction_dir,
            device=device,
            nsd_subjects=args.nsd_subjects,
            rois=args.rois,
            overwrite_predictions=args.overwrite_predictions,
        )
    if args.prediction_only:
        log(f"prediction shard completed -> {prediction_dir}")
        return 0
    source_predictions = load_source_tensor(
        prediction_dir,
        args.checkpoint_root,
        args.nsd_subjects,
        args.rois,
    )
    log(f"source tensor: shape={source_predictions.shape}")
    status_by_target = {}
    if args.analysis_units is not None:
        unit_rows = analysis_units.read_path(args.analysis_units)
        status_by_target = {
            (row["subject"], row["target_key"]): row for row in unit_rows
        }
    fit_targets(
        source_predictions=source_predictions,
        laion_data_dir=args.laion_data_dir,
        response_dir=args.response_dir,
        output_dir=args.output_dir,
        nsd_subjects=args.nsd_subjects,
        laion_subjects=args.laion_subjects,
        rois=args.rois,
        sizes=args.sizes,
        repeats=args.repeats,
        seed=args.seed,
        status_by_target=status_by_target,
    )
    log(f"completed -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
