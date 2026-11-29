#!/usr/bin/env python3
"""Reproduce NSD linear and average ensembles from raw individual predictions.

For each target subject and ROI:
  * the seven other individual-20K models generate source predictions;
  * linear-ensemble weights are fit by OLS on random subsets of the target
    subject's raw training presentations;
  * each training size is repeated 100 times with random.seed(repeat), matching
    the released ensemble.py;
  * target responses remain on their original beta scale.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression


ROIS = ("V1v", "FFA1", "EBA", "PPA")
SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_rows_from_h5(path: Path, rows: np.ndarray) -> np.ndarray:
    unique_rows, inverse = np.unique(rows.astype(np.int64), return_inverse=True)
    with h5py.File(path, "r") as stream:
        images = np.asarray(stream["stimuli"][unique_rows], dtype=np.uint8)
    return images[inverse]


def instantiate_model(source: Path, device: torch.device):
    sys.path.insert(0, str(source))
    from models import Encoder, FeatCore, SimpleLinear

    core = FeatCore(pretrained=True, finetune=True)
    readout = SimpleLinear(
        core(torch.randn(1, 3, 256, 256)).size()[1:],
        1,
    )
    return Encoder(core, readout).to(device)


def load_individual_model(
    checkpoint_path: Path,
    source: Path,
    device: torch.device,
):
    model = instantiate_model(source, device)
    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def predict_images(
    model,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(
                np.asarray(images[start : start + batch_size], dtype=np.float32)
            ).to(device)
            batch = (batch / 255.0 - mean) / std
            output.append(model(batch).cpu().numpy().ravel())
    return np.concatenate(output)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, required=True, choices=range(1, 9))
    parser.add_argument("--rois", nargs="+", choices=ROIS, default=list(ROIS))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects" / "revision",
    )
    parser.add_argument(
        "--nsd-root", type=Path, default=Path("/nfs/z1/zhenlab/NSD")
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "data"
        / "nsd_preprocessed"
        / "nsddata",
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
        "--output-root",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "results"
        / "nsd_ensemble_raw",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    project = args.project_root
    prepared = args.prepared_dir
    checkpoints = args.checkpoint_root
    source = project / "code" / "source_code"
    subject = args.subject

    split = np.load(prepared / f"S{subject}_splits.npz")
    train_trials = split["train_trials"].astype(np.int64)
    train_rows = split["train_feature_rows"].astype(np.int64)
    test_rows = split["test_feature_rows"].astype(np.int64)
    all_responses = np.load(
        prepared / f"S{subject}_responses_all_trials.npy",
        allow_pickle=True,
    ).tolist()
    test_responses = np.load(
        prepared / f"S{subject}_test_responses.npy",
        allow_pickle=True,
    ).tolist()
    stimulus_path = (
        args.nsd_root
        / "nsddata_stimuli"
        / "stimuli"
        / "nsd"
        / f"S{subject}_stimuli_227.h5py"
    )

    unique_train_rows, train_inverse = np.unique(train_rows, return_inverse=True)
    unique_test_rows, test_inverse = np.unique(test_rows, return_inverse=True)
    train_images = read_rows_from_h5(stimulus_path, unique_train_rows)
    test_images = read_rows_from_h5(stimulus_path, unique_test_rows)
    log(
        f"S{subject}: train rows={len(train_rows)}, unique train images="
        f"{len(unique_train_rows)}, test={len(test_rows)}"
    )

    other_subjects = [j for j in range(1, 9) if j != subject]
    for roi in args.rois:
        y_train = np.asarray(all_responses[roi]).reshape(-1)[train_trials]
        y_test = np.asarray(test_responses[roi]).reshape(-1)
        x_train_unique = np.empty(
            (len(unique_train_rows), len(other_subjects)), dtype=np.float32
        )
        x_test_unique = np.empty(
            (len(unique_test_rows), len(other_subjects)), dtype=np.float32
        )

        for column, source_subject in enumerate(other_subjects):
            checkpoint = (
                checkpoints
                / f"S{source_subject}"
                / roi
                / f"best_resnet50_{roi}_individual_linear.pth.tar"
            )
            log(f"S{subject}/{roi}: loading source S{source_subject}")
            model = load_individual_model(checkpoint, source, device)
            x_train_unique[:, column] = predict_images(
                model, train_images, device
            )
            x_test_unique[:, column] = predict_images(
                model, test_images, device
            )
            del model
            torch.cuda.empty_cache()

        x_train = x_train_unique[train_inverse]
        x_test = x_test_unique[test_inverse]

        average_prediction = x_test.mean(axis=1)
        average_r = float(pearsonr(average_prediction, y_test)[0])
        log(f"S{subject}/{roi}: average ensemble r={average_r:.4f}")

        for train_size in args.sizes:
            if train_size > len(y_train):
                continue
            predictions = np.empty((args.repeats, len(y_test)), dtype=np.float32)
            parameters = np.empty(
                (args.repeats, len(other_subjects) + 1), dtype=np.float32
            )
            correlations = np.empty(args.repeats, dtype=np.float32)
            for repeat in range(args.repeats):
                random.seed(repeat)
                indices = random.sample(range(len(y_train)), train_size)
                regressor = LinearRegression()
                regressor.fit(x_train[indices], y_train[indices])
                prediction = regressor.predict(x_test)
                predictions[repeat] = prediction
                parameters[repeat, :-1] = regressor.coef_
                parameters[repeat, -1] = regressor.intercept_
                correlations[repeat] = pearsonr(prediction, y_test)[0]

            output_dir = args.output_root / "linear" / f"S{subject}_{roi}"
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                output_dir / f"size{train_size}.npz",
                pred=predictions,
                params=parameters,
                acc=correlations,
                test_true=y_test,
                source_subjects=np.asarray(other_subjects),
                target_subject=subject,
                roi=roi,
                train_size=train_size,
            )
            log(
                f"S{subject}/{roi} linear size={train_size}: "
                f"mean r={correlations.mean():.4f} "
                f"SD={correlations.std(ddof=1):.4f}"
            )

        average_dir = args.output_root / "average" / f"S{subject}_{roi}"
        average_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            average_dir / "average.npz",
            pred=average_prediction,
            acc=average_r,
            test_true=y_test,
            source_subjects=np.asarray(other_subjects),
            target_subject=subject,
            roi=roi,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
