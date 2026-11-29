"""Helpers shared by repeated-subset training and ISC summaries."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def repeat_seed(repeat: int, base_seed: int = 0) -> int:
    """Return a distinct training seed while preserving the original seed at repeat 0."""
    repeat = int(repeat)
    if repeat < 0:
        raise ValueError("repeat must be non-negative")
    if repeat == 0:
        return int(base_seed)
    return int(base_seed) + 1000 + repeat


def repeat_directory(root: str | Path, repeat: int) -> Path:
    repeat = int(repeat)
    if repeat < 0:
        raise ValueError("repeat must be non-negative")
    return Path(root) / f"rep_{repeat:03d}"


def row_correlation(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered * centered, axis=1))
    if np.any(norm == 0):
        raise ValueError("cannot compute correlations for constant rows")
    normalized = centered / norm[:, None]
    return normalized @ normalized.T


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    indices = np.triu_indices_from(matrix, k=1)
    return np.asarray(matrix[indices], dtype=np.float64)


def isc_points(values: np.ndarray) -> np.ndarray:
    return upper_triangle(row_correlation(values))


def consistency(measured_points: np.ndarray, predicted_points: np.ndarray) -> float:
    measured = np.asarray(measured_points, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted_points, dtype=np.float64).reshape(-1)
    if measured.shape != predicted.shape:
        raise ValueError(
            f"measured and predicted shapes differ: {measured.shape} vs {predicted.shape}"
        )
    measured = measured - measured.mean()
    predicted = predicted - predicted.mean()
    denominator = np.sqrt(
        np.sum(measured * measured) * np.sum(predicted * predicted)
    )
    if denominator == 0:
        raise ValueError("consistency is undefined for constant inputs")
    return float(np.sum(measured * predicted) / denominator)


def summarize_values(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("summary requires a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("summary contains non-finite values")
    return {
        "n_repeats": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "p2.5": float(np.percentile(values, 2.5)),
        "p97.5": float(np.percentile(values, 97.5)),
    }


def summarize_distribution(values: np.ndarray) -> dict[str, float | int]:
    """Summarize a sampling distribution with median and robust quantiles."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("summary requires a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("summary contains non-finite values")
    return {
        "n_repeats": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "p2.5": float(np.percentile(values, 2.5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p97.5": float(np.percentile(values, 97.5)),
        "negative_fraction": float(np.mean(values < 0)),
    }


def paired_differences(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return left-right differences without changing repeat order."""
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        raise ValueError(
            f"paired arrays differ in shape: {left.shape} vs {right.shape}"
        )
    return left - right


def completed_training_result(
    path: str | Path,
    model_seed: int,
    subset_seed: int,
) -> bool:
    """Check that a result contains the requested n=300 repeat."""
    path = Path(path)
    if not path.is_file():
        return False
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row.get("train_size") == "300"
                and row.get("test_r") not in (None, "", "nan")
                and row.get("seed") == str(model_seed)
                and row.get("subset_seed") == str(subset_seed)
            ):
                return True
    return False
