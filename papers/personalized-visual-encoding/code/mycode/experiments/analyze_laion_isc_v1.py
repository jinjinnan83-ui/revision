#!/usr/bin/env python3
"""Analyze measured and predicted ISC for the five LAION model families."""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp_scratch_model import ROIS, SUBJECTS, build_data  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v1_analysis  # noqa: E402
from common import analysis_units  # noqa: E402

PAIRS = tuple(combinations(range(len(SUBJECTS)), 2))
MODELS = ("individual", "scratch", "finetuned", "linear", "average")
LABELS = {
    "individual": "Individual-20K",
    "scratch": "Scratch @300",
    "finetuned": "Finetuned @300",
    "linear": "Linear ensemble @300",
    "average": "Average ensemble @0",
}
ROI_COLORS = {
    "V1v": "#0072B2",
    "FFA1": "#E69F00",
    "EBA": "#009E73",
    "PPA": "#CC79A7",
}
ROI_MARKERS = {
    "V1v": "o",
    "FFA1": "s",
    "EBA": "^",
    "PPA": "D",
}


def row_correlation(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered * centered, axis=1))
    normalized = centered / norm[:, None]
    return normalized @ normalized.T


def isc_points(values: np.ndarray, pairs=PAIRS) -> np.ndarray:
    matrix = row_correlation(values)
    return np.asarray([matrix[i, j] for i, j in pairs])


def consistency(
    measured_points: np.ndarray,
    predicted_points: np.ndarray,
) -> np.ndarray:
    measured = measured_points.ravel()
    predicted = predicted_points.reshape(len(predicted_points), -1)
    predicted = predicted - predicted.mean(axis=1, keepdims=True)
    measured = measured - measured.mean()
    numerator = predicted @ measured
    denominator = np.sqrt(
        np.sum(predicted * predicted, axis=1) * np.sum(measured * measured)
    )
    return numerator / denominator


def concatenate_roi_vectors(values_by_roi: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(values_by_roi[roi], dtype=float) for roi in ROIS if roi in values_by_roi]
    )


def permutation_p_dynamic(
    measured_by_roi: dict[str, np.ndarray],
    predicted_by_roi: dict[str, dict[str, np.ndarray]],
    rng: np.random.Generator,
    n_permutations: int,
) -> tuple[float, np.ndarray]:
    rois = [roi for roi in ROIS if roi in predicted_by_roi]
    measured = concatenate_roi_vectors(
        {roi: measured_by_roi[roi] for roi in rois}
    )
    observed = float(
        consistency(
            measured[None, :],
            np.concatenate(
                [predicted_by_roi[roi]["mean"] for roi in rois]
            )[None, :],
        )[0]
    )
    null = np.empty(n_permutations, dtype=float)
    for permutation in range(n_permutations):
        pieces = []
        for roi in rois:
            values = predicted_by_roi[roi]["mean"]
            pieces.append(values[rng.permutation(len(values))])
        null[permutation] = float(
            consistency(measured[None, :], np.concatenate(pieces)[None, :])[0]
        )
    p_value = (1 + np.sum(null >= observed)) / (1 + n_permutations)
    return float(p_value), null


def bootstrap_dynamic(
    measured_by_roi: dict[str, np.ndarray],
    predicted_by_roi: dict[str, dict[str, np.ndarray]],
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    rois = [roi for roi in ROIS if roi in predicted_by_roi]
    values = []
    for _ in range(n_boot):
        pieces_m, pieces_p = [], []
        for roi in rois:
            n = len(measured_by_roi[roi])
            order = rng.integers(0, n, size=n)
            pieces_m.append(measured_by_roi[roi][order])
            pieces_p.append(predicted_by_roi[roi]["mean"][order])
        measured = np.concatenate(pieces_m)
        predicted = np.concatenate(pieces_p)
        values.append(float(pearsonr(measured, predicted)[0]))
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running = 1.0
    for rank in range(len(p_values), 0, -1):
        index = order[rank - 1]
        running = min(running, p_values[index] * len(p_values) / rank)
        adjusted[index] = running
    return np.clip(adjusted, 0.0, 1.0)


def pair_permutation_p(
    measured_points: np.ndarray,
    predicted_points: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
) -> tuple[float, np.ndarray]:
    observed = float(consistency(measured_points, predicted_points).mean())
    null = np.empty(n_permutations, dtype=np.float64)
    for permutation in range(n_permutations):
        pieces = []
        for roi_index in range(len(ROIS)):
            order = rng.permutation(len(PAIRS))
            pieces.append(predicted_points[:, roi_index, order])
        shuffled = np.stack(pieces, axis=1)
        null[permutation] = consistency(measured_points, shuffled).mean()
    p_value = (
        1 + np.sum(null >= observed)
    ) / (1 + n_permutations)
    return float(p_value), null


def bootstrap_ci(
    measured_points: np.ndarray,
    predicted_points: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    values = []
    for _ in range(n_boot):
        order = rng.integers(0, len(PAIRS), size=len(PAIRS))
        measured = measured_points[:, order].ravel()
        repeat_values = []
        for repeat in range(len(predicted_points)):
            predicted = predicted_points[repeat][:, order].ravel()
            repeat_values.append(float(pearsonr(measured, predicted)[0]))
        values.append(float(np.mean(repeat_values)))
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def load_accuracy(root: Path, expected_manifest_sha256: str) -> dict[str, float]:
    accuracy = {}
    individual_frames = [
        pd.read_csv(path)
        for path in sorted((root / "individual20k").glob("res_*.csv"))
    ]
    individual = (
        pd.concat(individual_frames, ignore_index=True)
        if individual_frames
        else pd.DataFrame(columns=["manifest_sha256", "test_r"])
    )
    if "manifest_sha256" not in individual.columns or not (
        individual["manifest_sha256"].astype(str) == expected_manifest_sha256
    ).all():
        raise RuntimeError("individual predictions do not match the run manifest")
    accuracy["individual"] = (
        float(individual.test_r.mean()) if len(individual) else float("nan")
    )
    for model, folder, pattern in (
        ("scratch", "scratch_model", "res_*_imagenet.csv"),
        ("finetuned", "finetuned_model", "res_*_finetuned.csv"),
    ):
        checkpoint_results = root / "isc_checkpoints" / model
        source = (
            checkpoint_results
            if checkpoint_results.is_dir()
            else root / folder
        )
        frames = [
            pd.read_csv(path)
            for path in sorted(source.glob(pattern))
        ]
        frame = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=["manifest_sha256", "train_size", "test_r"])
        )
        if "manifest_sha256" not in frame.columns or not (
            frame["manifest_sha256"].astype(str) == expected_manifest_sha256
        ).all():
            raise RuntimeError(f"{model} results do not match the run manifest")
        accuracy[model] = (
            float(frame[frame.train_size == 300].test_r.mean())
            if len(frame)
            else float("nan")
        )
    ensemble_path = root / "ensemble/ensemble_results.csv"
    ensemble = (
        pd.read_csv(ensemble_path)
        if ensemble_path.is_file()
        else pd.DataFrame(columns=["model", "train_size", "r", "manifest_sha256"])
    )
    if "manifest_sha256" not in ensemble.columns or not (
        ensemble["manifest_sha256"].astype(str) == expected_manifest_sha256
    ).all():
        raise RuntimeError("ensemble results do not match the run manifest")
    accuracy["linear"] = float(
        ensemble[
            (ensemble.model == "linear") & (ensemble.train_size == 300)
        ].r.mean()
    )
    accuracy["average"] = float(
        ensemble[ensemble.model == "average"].r.mean()
    )
    return accuracy


def make_scatter_figure(
    predicted_by_roi: dict[str, dict[str, np.ndarray]],
    summary: pd.DataFrame,
    output_stem: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.4))
    axes_flat = axes.ravel()
    for ax, model in zip(axes_flat, MODELS):
        rois = [
            roi for roi in ROIS
            if roi in predicted_by_roi.get(model, {})
        ]
        x_all, y_all = [], []
        for roi in rois:
            x = predicted_by_roi[model][roi]["measured"]
            y = predicted_by_roi[model][roi]["mean"]
            x_all.append(x)
            y_all.append(y)
            ax.scatter(
                x,
                y,
                s=30,
                color=ROI_COLORS[roi],
                marker=ROI_MARKERS[roi],
                alpha=0.85,
                edgecolors="white",
                linewidths=0.35,
                label=roi,
            )
        x_all = np.concatenate(x_all) if x_all else np.array([])
        y_all = np.concatenate(y_all) if y_all else np.array([])
        if len(x_all) < 2 or np.std(x_all) == 0 or np.std(y_all) == 0:
            ax.set_title(f"{LABELS[model]}\nISC unavailable")
            continue
        slope, intercept = np.polyfit(x_all, y_all, 1)
        line_x = np.linspace(x_all.min(), x_all.max(), 100)
        ax.plot(line_x, slope * line_x + intercept, color="#333333", lw=1.1)
        row = summary[summary.model == model].iloc[0]
        ax.set_title(
            f"{LABELS[model]}\nr = {row.consistency_r:.3f}, "
            f"p = {row.permutation_p:.4g}"
        )
        ax.set_xlabel("ISC measurement")
        ax.set_ylabel("ISC prediction")
        ax.axhline(0, color="#bbbbbb", lw=0.7, ls=":")
        ax.axvline(0, color="#bbbbbb", lw=0.7, ls=":")
        ax.grid(alpha=0.2, ls=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes_flat[0].legend(frameon=False, fontsize=7, loc="best")
    for ax in axes_flat[len(MODELS) :]:
        ax.axis("off")
    fig.suptitle(
        "Prediction consistency: measured versus predicted between-subject ISC\n"
        "(each point = one subject pair; 4 ROIs; linear ensemble uses mean of 100 fits)",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_accuracy_consistency_figure(
    summary: pd.DataFrame,
    output_stem: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.7, 4.3))
    for row in summary.itertuples():
        if not np.isfinite(row.accuracy) or not np.isfinite(row.consistency_r):
            continue
        ax.scatter(
            row.accuracy,
            row.consistency_r,
            s=100,
            color=ROI_COLORS["V1v"],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
        )
        ax.annotate(
            LABELS[row.model],
            (row.accuracy, row.consistency_r),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
        )
    ax.axhline(0, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("Held-out accuracy (mean Pearson r)")
    ax.set_ylabel("Prediction consistency (r)")
    ax.set_title("Accuracy versus preservation of individual differences")
    ax.grid(alpha=0.2, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "projects/revision",
    )
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=v1_analysis.DEFAULT_SEED)
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--variant", default=v1_analysis.DEFAULT_VARIANT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument("--prediction-dir", type=Path, default=None)
    parser.add_argument("--prediction-status", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = v1_analysis.results_root(args.scope) / "isc"
    v1_analysis.assert_v1_path(args.output_dir, "output_dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    v1_analysis.PROJECT = args.root
    results_root = args.results_root or v1_analysis.results_root(args.scope)
    response_dir = args.response_dir or v1_analysis.response_dir(
        args.scope, args.variant
    )
    v1_analysis.assert_v1_path(results_root, "results_root")
    v1_analysis.assert_v1_path(response_dir, "response_dir")
    status_by_target = {}
    if args.analysis_units is not None:
        unit_rows = analysis_units.read_path(args.analysis_units)
        status_by_target = {
            (row["subject"], row["target_key"]): row for row in unit_rows
        }
    prediction_root = args.prediction_dir or (results_root / "isc_inputs/predictions")
    v1_analysis.assert_v1_path(prediction_root, "prediction_dir")
    prediction_status_path = (
        args.prediction_status
        or prediction_root / "isc_prediction_status.csv"
    )
    if not prediction_status_path.is_file():
        raise FileNotFoundError(
            f"Missing ISC prediction status table: {prediction_status_path}"
        )
    prediction_status_frame = pd.read_csv(prediction_status_path)
    required_prediction_status = {
        "subject",
        "roi",
        "available_models",
    }
    if not required_prediction_status.issubset(prediction_status_frame.columns):
        raise RuntimeError(
            f"{prediction_status_path}: missing columns "
            f"{sorted(required_prediction_status - set(prediction_status_frame.columns))}"
        )
    if prediction_status_frame.duplicated(["subject", "roi"]).any():
        raise RuntimeError(
            f"{prediction_status_path}: duplicate subject/ROI rows"
        )
    prediction_status = {
        (str(row.subject), str(row.roi)): str(row.available_models)
        for row in prediction_status_frame.itertuples()
    }

    active_subjects: dict[str, list[str]] = {}
    targets_by_target: dict[tuple[str, str], np.ndarray] = {}
    reference_indices = None
    for roi in ROIS:
        active = []
        for subject in SUBJECTS:
            status_row = status_by_target.get((subject, f"main:{roi}"))
            if status_by_target and status_row is None:
                raise RuntimeError(
                    f"analysis_units is missing {subject}/main:{roi}"
                )
            if status_row is None or status_row["analysis_status"] == "eligible":
                active.append(subject)
        if len(active) < 2:
            continue
        targets = []
        for subject in active:
            data = build_data(
                subject,
                roi,
                n_val=500,
                seed=0,
                response_dir=response_dir,
            )
            if reference_indices is None:
                reference_indices = data["test_img"]
            elif not np.array_equal(reference_indices, data["test_img"]):
                raise RuntimeError("Test image order differs across targets")
            targets.append(data["test_y"])
        for subject, target in zip(active, targets):
            targets_by_target[(subject, roi)] = target
        active_subjects[roi] = active

    predicted_points: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    isc_pair_rows = []
    summary_rows = []
    accuracy = load_accuracy(
        results_root,
        v1_analysis.protocol_manifest(args.scope)["manifest_sha256"],
    )
    for model in MODELS:
        model_by_roi = {}
        for roi, active in active_subjects.items():
            predictions = []
            prediction_subjects = []
            for subject in active:
                path = prediction_root / model / f"{subject}_{roi}.npy"
                available_models = prediction_status.get((subject, roi))
                if available_models is None:
                    raise RuntimeError(
                        f"ISC prediction status missing {subject}/{roi}"
                    )
                if not path.is_file():
                    if model not in available_models.split(";"):
                        continue
                    raise RuntimeError(
                        f"ISC prediction status says {model} is available for "
                        f"{subject}/{roi}, but {path} is missing"
                    )
                if model not in available_models.split(";"):
                    raise RuntimeError(
                        f"{path}: file exists but prediction status marks "
                        f"{model} unavailable for {subject}/{roi}"
                    )
                values = np.load(path)
                if values.ndim == 1:
                    values = values[None, :]
                predictions.append(values)
                prediction_subjects.append(subject)
            if len(prediction_subjects) < 2:
                continue
            values = np.stack(predictions, axis=1)
            if values.shape[0] == 0:
                continue
            local_pairs = tuple(
                combinations(range(len(prediction_subjects)), 2)
            )
            points = np.stack(
                [
                    isc_points(values[repeat], pairs=local_pairs)
                    for repeat in range(values.shape[0])
                ]
            )
            measured = isc_points(
                np.stack(
                    [
                        targets_by_target[(subject, roi)]
                        for subject in prediction_subjects
                    ]
                ),
                pairs=local_pairs,
            )
            model_by_roi[roi] = {
                "points": points,
                "mean": points.mean(axis=0),
                "measured": measured,
                "subjects": prediction_subjects,
            }

        rois = [roi for roi in ROIS if roi in model_by_roi]
        if rois:
            measured = concatenate_roi_vectors(
                {roi: model_by_roi[roi]["measured"] for roi in rois}
            )
            predicted_repeats = np.stack(
                [
                    concatenate_roi_vectors(
                        {
                            roi: model_by_roi[roi]["points"][repeat]
                            for roi in rois
                        }
                    )
                    for repeat in range(
                        min(model_by_roi[roi]["points"].shape[0] for roi in rois)
                    )
                ]
            )
            repeat_r = consistency(
                measured[None, :],
                predicted_repeats[:, None, :],
            )
            mean_predicted_isc = predicted_repeats.mean(axis=0)
            mean_prediction_consistency = float(
                consistency(
                    measured[None, :],
                    mean_predicted_isc[None, :],
                )[0]
            )
            permutation_p, null = permutation_p_dynamic(
                {
                    roi: model_by_roi[roi]["measured"]
                    for roi in rois
                },
                model_by_roi,
                rng,
                args.permutations,
            )
            ci_low, ci_high = bootstrap_dynamic(
                {
                    roi: model_by_roi[roi]["measured"]
                    for roi in rois
                },
                model_by_roi,
                rng,
                args.bootstrap,
            )
            for roi in rois:
                prediction_subjects = model_by_roi[roi]["subjects"]
                for pair_index, (left, right) in enumerate(
                    combinations(range(len(prediction_subjects)), 2)
                ):
                    repeat_values = model_by_roi[roi]["points"][:, pair_index]
                    isc_pair_rows.append(
                        {
                            "model": model,
                            "roi": roi,
                            "pair": (
                                f"{prediction_subjects[left]}-"
                                f"{prediction_subjects[right]}"
                            ),
                            "isc_measurement": model_by_roi[roi]["measured"][
                                pair_index
                            ],
                            "isc_prediction": repeat_values.mean(),
                            "isc_prediction_sd": repeat_values.std(ddof=1)
                            if len(repeat_values) > 1
                            else 0.0,
                        }
                    )
            summary_status = "tested"
            n_points = len(measured)
            predicted_mean = float(predicted_repeats.mean())
            null_for_save = null
        else:
            repeat_r = np.array([np.nan])
            permutation_p = float("nan")
            ci_low = ci_high = float("nan")
            summary_status = "unavailable"
            n_points = 0
            predicted_mean = float("nan")
            mean_prediction_consistency = float("nan")
            null_for_save = np.array([])

        predicted_points[model] = model_by_roi
        summary_rows.append(
            {
                "model": model,
                "label": LABELS[model],
                "train_size": 0
                if model == "average"
                else -1
                if model == "individual"
                else args.train_size,
                "accuracy": accuracy.get(model, float("nan")),
                "n_points": n_points,
                "rois_available": ";".join(rois),
                "analysis_status": summary_status,
                # Figure 4 aggregates predictions across repeated fits, so the
                # reported r must use the mean predicted ISC. The separate mean
                # of single-fit r values is retained as a robustness diagnostic.
                "consistency_r": mean_prediction_consistency,
                "consistency_r_mean_repeats": float(np.nanmean(repeat_r))
                if np.isfinite(repeat_r).any()
                else float("nan"),
                "consistency_sd_repeats": float(np.nanstd(repeat_r, ddof=1))
                if np.isfinite(repeat_r).sum() > 1
                else 0.0,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "permutation_p": permutation_p,
                "measured_isc_mean": float(np.nanmean(measured))
                if rois
                else float("nan"),
                "predicted_isc_mean": predicted_mean,
            }
        )
        np.savez_compressed(
            args.output_dir / f"null_{model}.npz",
            measured_points=measured if rois else np.array([]),
            predicted_points=predicted_mean,
            predicted_repeats=predicted_repeats if rois else np.array([]),
            null=null_for_save,
        )
        print(
            f"{model:10s} r={summary_rows[-1]['consistency_r']:.4f} "
            f"p_perm={permutation_p:.5f} status={summary_status}"
        )

    summary = pd.DataFrame(summary_rows)
    summary["bonferroni_p"] = np.where(
        summary["permutation_p"].notna(),
        np.minimum(1.0, summary["permutation_p"] * summary["permutation_p"].notna().sum()),
        np.nan,
    )
    summary["fdr_q"] = np.nan
    finite = summary["permutation_p"].notna()
    if finite.any():
        summary.loc[finite, "fdr_q"] = bh_fdr(
            summary.loc[finite, "permutation_p"].to_numpy()
        )
    summary.to_csv(args.output_dir / "isc_summary.csv", index=False)
    pd.DataFrame(isc_pair_rows).to_csv(
        args.output_dir / "isc_pairs.csv",
        index=False,
    )
    make_scatter_figure(
        predicted_points,
        summary,
        args.output_dir / "fig_isc_scatter",
    )
    make_accuracy_consistency_figure(
        summary,
        args.output_dir / "fig_accuracy_vs_consistency",
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
