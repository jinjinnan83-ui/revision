#!/usr/bin/env python3
"""Generate n=300 test-set predictions for the five LAION model families."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp_scratch_model import ROIS, SUBJECTS, build_data  # noqa: E402
from gen_individual_predictions import build_model  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import analysis_units, provenance_v2  # noqa: E402
from training_utils import load_json, sha256_file  # noqa: E402
import v1_analysis  # noqa: E402  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class TestStimuli(Dataset):
    def __init__(self, stimuli: np.ndarray, indices: np.ndarray):
        self.stimuli = stimuli
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        image = np.asarray(self.stimuli[index], dtype=np.float32).copy()
        tensor = torch.from_numpy(image).div_(255.0)
        return (tensor - MEAN) / STD, index


@torch.inference_mode()
def predict_checkpoint(
    checkpoint: Path,
    expected_subject: str,
    expected_roi: str,
    expected_train_size: int,
    stimuli: np.ndarray,
    test_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    workers: int,
    manifest_sha256: str,
    stimuli_sha256: str,
) -> np.ndarray:
    model = build_model().to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    provenance_v2.validate_provenance_v2(state.get("provenance", {}))
    if state["provenance"].get("manifest_sha256") != manifest_sha256:
        raise RuntimeError(f"{checkpoint}: protocol manifest differs")
    if state["provenance"].get("stimuli_sha256") != stimuli_sha256:
        raise RuntimeError(f"{checkpoint}: stimuli cache differs")
    for key, expected in (
        ("subject", expected_subject),
        ("roi", expected_roi),
        ("train_size", expected_train_size),
    ):
        if state.get(key) != expected:
            raise RuntimeError(
                f"{checkpoint}: metadata {key}={state.get(key)!r}, "
                f"expected {expected!r}"
            )
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    loader = DataLoader(
        TestStimuli(stimuli, test_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    output = []
    for batch, _ in loader:
        output.append(model(batch.to(device, non_blocking=True)).squeeze(1).cpu())
    values = torch.cat(output).numpy()
    if values.shape != (len(test_indices),):
        raise RuntimeError(
            f"{checkpoint}: prediction shape {values.shape}, "
            f"expected {(len(test_indices),)}"
        )
    if not np.isfinite(values).all():
        raise RuntimeError(f"{checkpoint}: non-finite predictions")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return values.astype(np.float32)


def save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values)
    temporary.replace(path)


def _load_source_prediction(
    prediction_dir: Path,
    subject: str,
    roi: str,
    test_indices: np.ndarray,
) -> np.ndarray:
    path = prediction_dir / f"pred_{subject}_{roi}.npy"
    metadata = load_json(prediction_dir / f"pred_{subject}_{roi}.json")
    checkpoint = Path(metadata["checkpoint_path"])
    if metadata["checkpoint_sha256"] != sha256_file(checkpoint):
        raise RuntimeError(f"Checkpoint changed after prediction: {checkpoint}")
    if metadata["prediction_sha256"] != sha256_file(path):
        raise RuntimeError(f"Prediction cache checksum mismatch: {path}")
    if not metadata.get("manifest_sha256"):
        raise RuntimeError(f"{path}: prediction cache predates provenance v2")
    return np.load(path)[test_indices]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects/revision",
    )
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--variant", default=v1_analysis.DEFAULT_VARIANT)
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("individual", "scratch", "finetuned", "linear", "average"),
        default=("individual", "scratch", "finetuned", "linear", "average"),
    )
    parser.add_argument("--laion-root", type=Path, default=None)
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--stimuli", type=Path, default=None)
    parser.add_argument("--individual-dir", type=Path, default=None)
    parser.add_argument("--ensemble-dir", type=Path, default=None)
    parser.add_argument("--ensemble-status", type=Path, default=None)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--finetuned-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root
    v1_analysis.PROJECT = root
    laion_root = args.laion_root or v1_analysis.results_root(args.scope)
    response_dir = args.response_dir or v1_analysis.response_dir(
        args.scope, args.variant, "main"
    )
    stimuli_path = args.stimuli or v1_analysis.stimuli_path()
    individual_dir = args.individual_dir or laion_root / "individual20k/preds"
    ensemble_dir = args.ensemble_dir or laion_root / "ensemble/parameters"
    ensemble_status_path = (
        args.ensemble_status
        or ensemble_dir.parent / "ensemble_status.csv"
    )
    if args.repeat is not None:
        repeat_root = (
            laion_root / "isc_training_repeats" / f"rep_{args.repeat:03d}"
        )
        default_scratch = repeat_root / "scratch"
        default_finetuned = repeat_root / "finetuned"
        default_output = repeat_root / "isc_predictions"
    else:
        default_scratch = laion_root / "isc_checkpoints/scratch"
        default_finetuned = laion_root / "isc_checkpoints/finetuned"
        default_output = laion_root / "isc_inputs/predictions"
    scratch_dir = args.scratch_dir or default_scratch
    finetuned_dir = args.finetuned_dir or default_finetuned
    output_dir = args.output_dir or default_output
    for role, path in (
        ("laion_root", laion_root),
        ("response_dir", response_dir),
        ("individual_dir", individual_dir),
        ("ensemble_dir", ensemble_dir),
        ("scratch_dir", scratch_dir),
        ("finetuned_dir", finetuned_dir),
        ("output_dir", output_dir),
    ):
        v1_analysis.assert_v1_path(path, role)
    selected_models = tuple(dict.fromkeys(args.models))
    status_by_target = {}
    if args.analysis_units is not None:
        units = analysis_units.read_path(args.analysis_units)
        status_by_target = {
            (row["subject"], row["target_key"]): row for row in units
        }
    ensemble_models = set(selected_models).intersection(("linear", "average"))
    ensemble_unavailable = {}
    if ensemble_models:
        if not ensemble_status_path.is_file():
            raise FileNotFoundError(
                f"Missing ensemble status table: {ensemble_status_path}"
            )
        status_frame = pd.read_csv(ensemble_status_path)
        required_status_columns = {
            "subject",
            "roi",
            "status",
            "reason",
            "n_sources",
        }
        if not required_status_columns.issubset(status_frame.columns):
            raise RuntimeError(
                f"{ensemble_status_path}: missing columns "
                f"{sorted(required_status_columns - set(status_frame.columns))}"
            )
        if status_frame.duplicated(["subject", "roi"]).any():
            raise RuntimeError(
                f"{ensemble_status_path}: duplicate subject/ROI status rows"
            )
        ensemble_unavailable = {
            (str(row.subject), str(row.roi)): str(row.status)
            for row in status_frame.itertuples()
            if str(row.status) != "available"
        }

    required = []
    prediction_status_rows = []
    for subject in SUBJECTS:
        for roi in ROIS:
            status_row = status_by_target.get((subject, f"main:{roi}"))
            if status_by_target and status_row is None:
                raise RuntimeError(
                    f"analysis_units is missing {subject}/main:{roi}"
                )
            analysis_status = (
                status_row["analysis_status"]
                if status_row is not None
                else "eligible"
            )
            if analysis_status != "eligible":
                prediction_status_rows.append(
                    {
                        "subject": subject,
                        "roi": roi,
                        "analysis_status": analysis_status,
                        "ensemble_status": "not_applicable",
                    }
                )
                continue
            ensemble_cell_status = ensemble_unavailable.get((subject, roi))
            ensemble_available = ensemble_cell_status is None
            prediction_status_rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "analysis_status": analysis_status,
                    "ensemble_status": (
                        "not_selected"
                        if not ensemble_models
                        else "available"
                        if ensemble_available
                        else ensemble_cell_status
                    ),
                }
            )
            need_individual_prediction = (
                "individual" in selected_models
                or (bool(ensemble_models) and ensemble_available)
            )
            if need_individual_prediction:
                required.extend(
                    [
                    individual_dir / f"pred_{subject}_{roi}.npy",
                    individual_dir / f"pred_{subject}_{roi}.json",
                    ]
                )
            if ensemble_models and ensemble_available:
                required.append(ensemble_dir / f"{subject}_{roi}.npz")
            if "scratch" in selected_models:
                required.append(
                    scratch_dir / f"ckpt_{subject}_{roi}_imagenet.pt"
                )
            if "finetuned" in selected_models:
                required.append(
                    finetuned_dir / f"ckpt_{subject}_{roi}_finetuned.pt"
                )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing ISC prediction inputs:\n" + "\n".join(missing)
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    stimuli = np.load(stimuli_path, mmap_mode="r")
    stimuli_sha256 = sha256_file(stimuli_path)

    predictions = {model: {} for model in selected_models}
    reference_test_indices = None
    for subject in SUBJECTS:
        for roi in ROIS:
            status_row = status_by_target.get((subject, f"main:{roi}"))
            if status_by_target and status_row is None:
                raise RuntimeError(
                    f"analysis_units is missing {subject}/main:{roi}"
                )
            if status_row is not None and status_row["analysis_status"] != "eligible":
                continue
            ensemble_available = (subject, roi) not in ensemble_unavailable
            data = build_data(
                subject,
                roi,
                n_val=500,
                seed=0,
                response_dir=response_dir,
            )
            test_indices = np.asarray(data["test_img"], dtype=np.int64)
            if reference_test_indices is None:
                reference_test_indices = test_indices
            elif not np.array_equal(reference_test_indices, test_indices):
                raise RuntimeError(
                    f"{subject}/{roi}: test image order differs across targets"
                )

            individual_path = individual_dir / f"pred_{subject}_{roi}.npy"
            if "individual" in selected_models:
                metadata = load_json(
                    individual_dir / f"pred_{subject}_{roi}.json"
                )
                checkpoint_path = Path(metadata["checkpoint_path"])
                if metadata["checkpoint_sha256"] != sha256_file(checkpoint_path):
                    raise RuntimeError(
                        f"Checkpoint changed after prediction: {checkpoint_path}"
                    )
                if metadata["prediction_sha256"] != sha256_file(individual_path):
                    raise RuntimeError(f"Checksum mismatch: {individual_path}")
                if metadata.get("manifest_sha256") != data["run_manifest"]["manifest_sha256"]:
                    raise RuntimeError(
                        f"{individual_path}: prediction belongs to another manifest"
                    )
                individual_full = np.load(individual_path)
                individual = individual_full[test_indices].astype(np.float32)
                predictions["individual"][(subject, roi)] = individual

            if "scratch" in selected_models:
                predictions["scratch"][(subject, roi)] = predict_checkpoint(
                    scratch_dir / f"ckpt_{subject}_{roi}_imagenet.pt",
                    subject,
                    roi,
                    args.train_size,
                    stimuli,
                    test_indices,
                    device,
                    args.batch_size,
                    args.workers,
                    data["run_manifest"]["manifest_sha256"],
                    stimuli_sha256,
                )
            if "finetuned" in selected_models:
                predictions["finetuned"][(subject, roi)] = predict_checkpoint(
                    finetuned_dir / f"ckpt_{subject}_{roi}_finetuned.pt",
                    subject,
                    roi,
                    args.train_size,
                    stimuli,
                    test_indices,
                    device,
                    args.batch_size,
                    args.workers,
                    data["run_manifest"]["manifest_sha256"],
                    stimuli_sha256,
                )

            if ensemble_models and ensemble_available:
                parameter_data = np.load(
                    ensemble_dir / f"{subject}_{roi}.npz",
                    allow_pickle=True,
                )
                source_subjects = parameter_data[
                    "source_subjects"
                ].astype(str).tolist()
                selected = np.flatnonzero(
                    parameter_data["train_sizes"] == args.train_size
                )
                if len(selected) == 0:
                    raise RuntimeError(
                        f"{subject}/{roi}: no parameters for n={args.train_size}"
                    )
                source_test = np.stack(
                    [
                        _load_source_prediction(
                            individual_dir,
                            source,
                            roi,
                            test_indices,
                        )
                        for source in source_subjects
                    ],
                    axis=1,
                )
                coefficients = parameter_data["coefficients"][selected]
                intercepts = parameter_data["intercepts"][selected]
                if "linear" in selected_models:
                    linear = source_test @ coefficients.T + intercepts[None, :]
                    predictions["linear"][(subject, roi)] = linear.T.astype(
                        np.float32
                    )
                if "average" in selected_models:
                    predictions["average"][(subject, roi)] = source_test.mean(
                        axis=1
                    ).astype(np.float32)

    for model, values in predictions.items():
        for (subject, roi), array in values.items():
            save_array(
                output_dir / model / f"{subject}_{roi}.npy",
                array,
            )
    for row in prediction_status_rows:
        key = (row["subject"], row["roi"])
        available_models = [
            model for model in selected_models if key in predictions[model]
        ]
        row["available_models"] = ";".join(available_models)
    save_array(
        output_dir / "test_image_indices.npy",
        np.asarray(reference_test_indices, dtype=np.int64),
    )
    pd.DataFrame(prediction_status_rows).to_csv(
        output_dir / "isc_prediction_status.csv",
        index=False,
    )
    print(
        f"Saved ISC predictions to {output_dir}: "
        f"models={','.join(selected_models)}; "
        f"individual-status targets={len(prediction_status_rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
