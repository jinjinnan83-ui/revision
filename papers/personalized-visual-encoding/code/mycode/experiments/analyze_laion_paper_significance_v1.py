#!/usr/bin/env python3
"""Recompute LAION model comparisons using the paper's statistical structure.

The two analysis levels are kept separate:

* learning-curve tests: paired two-sided exact Wilcoxon signed-rank tests
  between each small-data model and individual-20K at every training size;
* n=300 model comparison: a Friedman omnibus test across all available
  encoding models, followed by descriptive paired post-hoc comparisons with
  Benjamini-Hochberg FDR correction.

The analysis never pools subjects or ROIs. Subject is the paired/repeated
measurement unit, matching the original paper's use of subject-level accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, rankdata, t as student_t, wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import analysis_units, status_tables  # noqa: E402


ROIS = ("V1v", "FFA1", "EBA", "PPA")
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
TRAIN_SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
MODEL_ORDER = (
    "individual_20k",
    "scratch",
    "finetuned",
    "linear_ensemble",
    "average_ensemble",
)
NC_MODELS = ("across_nc", "within_nc")
ALL_MODELS = MODEL_ORDER + NC_MODELS
TRANSFER_STATUS_FIELDS = ("subject", "roi", "status", "reason")
CURVE_MODELS = ("scratch", "finetuned", "linear_ensemble")
LABELS = {
    "individual_20k": "Individual-20K",
    "scratch": "Scratch",
    "finetuned": "Finetuned",
    "linear_ensemble": "Linear ensemble",
    "average_ensemble": "Average ensemble",
    "across_nc": "Across-subject NC",
    "within_nc": "Within-subject NC",
}
COLORS = {
    "individual_20k": "#0072B2",
    "scratch": "#E69F00",
    "finetuned": "#56B4E9",
    "linear_ensemble": "#009E73",
    "average_ensemble": "#CC79A7",
    "across_nc": "#4D4D4D",
    "within_nc": "#B69A6B",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cells(label: str, expected: set, observed: set) -> None:
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"{label}: missing cells={missing[:20]} "
            f"(n={len(missing)}), unexpected cells={unexpected[:20]} "
            f"(n={len(unexpected)})"
        )


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 1.0
    for rank in range(len(p_values), 0, -1):
        index = order[rank - 1]
        running = min(running, p_values[index] * len(p_values) / rank)
        adjusted[index] = running
    return np.clip(adjusted, 0.0, 1.0)


def rank_biserial(difference: np.ndarray) -> float:
    difference = np.asarray(difference, dtype=float)
    nonzero = difference[difference != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def exact_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(difference == 0):
        return 0.0, 1.0
    result = wilcoxon(
        difference,
        alternative="two-sided",
        method="exact",
    )
    return float(result.statistic), float(result.pvalue)


def bootstrap_mean_ci(
    difference: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[float, float]:
    draws = rng.choice(
        np.asarray(difference, dtype=float),
        size=(n_boot, len(difference)),
        replace=True,
    )
    return tuple(float(value) for value in np.percentile(draws.mean(axis=1), [2.5, 97.5]))


def load_accuracy(
    root: Path,
    expected_repeats: int,
    expected_manifest_sha256: str,
    units_path: Path | None = None,
    ensemble_status_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    input_paths: list[Path] = []

    individual_paths = sorted((root / "individual20k").glob("res_*.csv"))
    for path in individual_paths:
        frame = pd.read_csv(path)
        if "manifest_sha256" not in frame.columns or not (
            frame["manifest_sha256"].astype(str) == expected_manifest_sha256
        ).all():
            raise RuntimeError(f"{path}: result provenance does not match run manifest")
        if len(frame) != 1:
            raise RuntimeError(f"{path}: expected one full-data row")
        row = frame.iloc[0]
        rows.append(
            {
                "subject": str(row.subject),
                "roi": str(row.roi),
                "model": "individual_20k",
                "train_size": -1,
                "r": float(row.test_r),
                "n_fits": 1,
                "r_sd_fits": 0.0,
            }
        )
        input_paths.append(path)

    for model, folder, pattern in (
        ("scratch", "scratch_model", "res_*_imagenet.csv"),
        ("finetuned", "finetuned_model", "res_*_finetuned.csv"),
    ):
        paths = sorted((root / folder).glob(pattern))
        for path in paths:
            frame = pd.read_csv(path)
            if "manifest_sha256" not in frame.columns or not (
                frame["manifest_sha256"].astype(str) == expected_manifest_sha256
            ).all():
                raise RuntimeError(f"{path}: result provenance does not match run manifest")
            observed = set(frame["train_size"].astype(int))
            if observed != set(TRAIN_SIZES):
                raise RuntimeError(
                    f"{path}: unexpected training sizes {sorted(observed)}"
                )
            for row in frame.itertuples():
                rows.append(
                    {
                        "subject": str(row.subject),
                        "roi": str(row.roi),
                        "model": model,
                        "train_size": int(row.train_size),
                        "r": float(row.test_r),
                        "n_fits": 1,
                        "r_sd_fits": 0.0,
                    }
                )
            input_paths.append(path)

    ensemble_path = root / "ensemble" / "ensemble_results.csv"
    ensemble = pd.read_csv(ensemble_path)
    if "manifest_sha256" not in ensemble.columns or not (
        ensemble["manifest_sha256"].astype(str) == expected_manifest_sha256
    ).all():
        raise RuntimeError(f"{ensemble_path}: result provenance does not match run manifest")
    input_paths.append(ensemble_path)

    average = ensemble[ensemble["model"].eq("average")]
    average_counts = average.groupby(["subject", "roi"]).size()
    if not average_counts.eq(1).all():
        raise RuntimeError("Average ensemble has duplicate subject/ROI fits")
    for row in average.itertuples():
        rows.append(
            {
                "subject": str(row.subject),
                "roi": str(row.roi),
                "model": "average_ensemble",
                "train_size": 0,
                "r": float(row.r),
                "n_fits": 1,
                "r_sd_fits": 0.0,
            }
        )

    linear = ensemble[ensemble["model"].eq("linear")].copy()
    cell_counts = linear.groupby(["subject", "roi", "train_size"])["repeat"].nunique()
    if not cell_counts.eq(expected_repeats).all():
        bad = cell_counts[~cell_counts.eq(expected_repeats)]
        raise RuntimeError(
            "Linear ensemble does not contain exactly "
            f"{expected_repeats} repeats per subject/ROI/size:\n{bad.head()}"
        )
    repeat_sets = linear.groupby(["subject", "roi", "train_size"])["repeat"].agg(
        lambda values: tuple(sorted(int(value) for value in values))
    )
    expected_repeat_set = tuple(range(expected_repeats))
    if not repeat_sets.map(lambda values: values == expected_repeat_set).all():
        raise RuntimeError("Linear ensemble repeat IDs are not exactly 0..N-1")

    for key, group in linear.groupby(["subject", "roi", "train_size"], sort=True):
        subject, roi, train_size = key
        rows.append(
            {
                "subject": str(subject),
                "roi": str(roi),
                "model": "linear_ensemble",
                "train_size": int(train_size),
                "r": float(group["r"].mean()),
                "n_fits": int(group["repeat"].nunique()),
                "r_sd_fits": float(group["r"].std(ddof=1)),
            }
        )

    frame = pd.DataFrame(rows)

    expected_audit = {}
    if units_path is not None:
        unit_rows = analysis_units.read_path(units_path)
        eligible_cells = {
            (row["subject"], row["roi"])
            for row in unit_rows
            if row["group"] == "main" and row["analysis_status"] == "eligible"
        }
        unavailable_ensemble = set()
        if ensemble_status_path is not None and ensemble_status_path.is_file():
            status = pd.read_csv(ensemble_status_path)
            required_status = {"subject", "roi", "status"}
            if not required_status.issubset(status.columns):
                raise RuntimeError(
                    f"{ensemble_status_path}: missing columns "
                    f"{sorted(required_status - set(status.columns))}"
                )
            unavailable_ensemble = {
                (str(row.subject), str(row.roi))
                for row in status.itertuples()
                if str(row.status) != "available"
            }

        expected_individual = eligible_cells
        expected_small = {
            (subject, roi, size)
            for subject, roi in eligible_cells
            for size in TRAIN_SIZES
        }
        expected_ensemble_cells = eligible_cells - unavailable_ensemble
        expected_ensemble = {
            (subject, roi, size)
            for subject, roi in expected_ensemble_cells
            for size in TRAIN_SIZES
        }
        observed_individual = set(
            map(
                tuple,
                frame.loc[
                    frame["model"].eq("individual_20k"), ["subject", "roi"]
                ].to_numpy(),
            )
        )
        for model in ("scratch", "finetuned"):
            observed = set(
                map(
                    tuple,
                    frame.loc[
                        frame["model"].eq(model),
                        ["subject", "roi", "train_size"],
                    ].to_numpy(),
                )
            )
            validate_cells(f"{model} result cells", expected_small, observed)
        validate_cells(
            "individual_20k result cells",
            expected_individual,
            observed_individual,
        )
        for model in ("linear_ensemble",):
            observed = set(
                map(
                    tuple,
                    frame.loc[
                        frame["model"].eq(model),
                        ["subject", "roi", "train_size"],
                    ].to_numpy(),
                )
            )
            validate_cells(f"{model} result cells", expected_ensemble, observed)
        observed_average = set(
            map(
                tuple,
                frame.loc[
                    frame["model"].eq("average_ensemble"), ["subject", "roi"]
                ].to_numpy(),
            )
        )
        validate_cells(
            "average_ensemble result cells",
            expected_ensemble_cells,
            observed_average,
        )
        expected_audit = {
            "analysis_units": str(units_path),
            "eligible_cells": sorted([list(item) for item in eligible_cells]),
            "ensemble_unavailable_cells": sorted(
                [list(item) for item in unavailable_ensemble]
            ),
        }

    repeat_audit = {
        "expected_repeats": expected_repeats,
        "linear_ensemble_observed_repeats": sorted(
            linear["repeat"].astype(int).unique().tolist()
        ),
        "linear_ensemble_rows": int(len(linear)),
        "linear_ensemble_cells": int(len(cell_counts)),
        "all_cells_have_expected_repeats": bool(
            cell_counts.eq(expected_repeats).all()
        ),
        "input_paths": {
            str(path): sha256_file(path) for path in input_paths
        },
        "expected_cells_audit": expected_audit,
    }
    return frame, repeat_audit


def audit_external_ensemble(
    root: Path,
    expected_repeats: int,
) -> dict:
    """Verify the NSD-to-LAION transfer ensemble used the same repeat count."""
    directory = root / "nsd_to_laion_ensemble"
    repeat_path = directory / "repeat_results.csv"
    metadata_path = directory / "run_metadata.json"
    repeats = pd.read_csv(repeat_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    status_path = directory / "transfer_status.csv"
    unavailable = set()
    status_rows = status_tables.read_csv(
        status_path,
        TRANSFER_STATUS_FIELDS,
        tolerate_empty_file=True,
        missing_ok=False,
    )
    if status_rows:
        unavailable = {
            (row["subject"], row["roi"])
            for row in status_rows
            if row["status"] != "available"
        }
    expected_sizes = tuple(int(value) for value in metadata["train_sizes"])
    observed_sizes = tuple(sorted(int(value) for value in repeats["train_size"].unique()))
    expected_cells = {
        (subject, roi, size)
        for subject in SUBJECTS
        for roi in ROIS
        if (subject, roi) not in unavailable
        for size in expected_sizes
    }
    cell_counts = repeats.groupby(["subject", "roi", "train_size"])["repeat"].nunique()
    observed_cells = set(cell_counts.index)
    observed_repeat_ids = tuple(sorted(int(value) for value in repeats["repeat"].unique()))
    passed = (
        int(metadata["repeats"]) == expected_repeats
        and observed_sizes == expected_sizes
        and observed_cells == expected_cells
        and cell_counts.eq(expected_repeats).all()
        and observed_repeat_ids == tuple(range(expected_repeats))
    )
    return {
        "status": "passed" if passed else "failed",
        "metadata_repeats": int(metadata["repeats"]),
        "expected_repeats": expected_repeats,
        "observed_repeat_ids": list(observed_repeat_ids),
        "train_sizes": list(observed_sizes),
        "ensemble_rows": int(len(repeats)),
        "subject_roi_size_cells": int(len(cell_counts)),
        "expected_subject_roi_size_cells": int(len(expected_cells)),
        "unavailable_cells": [
            {"subject": subject, "roi": roi}
            for subject, roi in sorted(unavailable)
        ],
        "missing_cells": [
            {"subject": subject, "roi": roi, "train_size": size}
            for subject, roi, size in sorted(expected_cells - observed_cells)
        ],
        "unexpected_cells": [
            {"subject": subject, "roi": roi, "train_size": size}
            for subject, roi, size in sorted(observed_cells - expected_cells)
        ],
        "all_cells_have_expected_repeats": bool(
            cell_counts.eq(expected_repeats).all()
        ),
        "repeat_results_sha256": sha256_file(repeat_path),
        "run_metadata_sha256": sha256_file(metadata_path),
    }


def audit_isc_repeats(root: Path, expected_repeats: int) -> dict:
    """Verify that the linear ISC analysis used the same number of OLS fits."""
    repeat_root = root / "isc_training_repeats"
    repeat_dirs = sorted(repeat_root.glob("rep_*"))
    if repeat_dirs:
        expected_names = {f"rep_{index:03d}" for index in range(5)}
        observed_names = {path.name for path in repeat_dirs}
        shapes = {}
        checksums = {}
        for repeat_dir in repeat_dirs:
            path = repeat_dir / "isc_analysis" / "null_linear.npz"
            if not path.is_file():
                return {
                    "status": "failed",
                    "reason": f"missing {path}",
                    "n_repeats": len(repeat_dirs),
                }
            with np.load(path, allow_pickle=True) as data:
                shapes[repeat_dir.name] = list(
                    int(value) for value in data["predicted_repeats"].shape
                )
            checksums[str(path)] = sha256_file(path)
        passed = (
            observed_names == expected_names
            and all(shape[0] == expected_repeats for shape in shapes.values())
        )
        return {
            "status": "passed" if passed else "failed",
            "n_repeats": len(repeat_dirs),
            "missing_repeat_dirs": sorted(expected_names - observed_names),
            "unexpected_repeat_dirs": sorted(observed_names - expected_names),
            "predicted_repeats_shapes": shapes,
            "expected_linear_fits": expected_repeats,
            "null_linear_sha256": checksums,
        }
    path = root / "isc" / "null_linear.npz"
    if not path.is_file():
        return {
            "status": "failed",
            "reason": f"missing both repeat analyses and legacy {path}",
            "expected_linear_fits": expected_repeats,
        }
    with np.load(path, allow_pickle=True) as data:
        shape = tuple(int(value) for value in data["predicted_repeats"].shape)
    return {
        "status": "passed" if shape[0] == expected_repeats else "failed",
        "predicted_repeats_shape": list(shape),
        "expected_linear_fits": expected_repeats,
        "null_linear_sha256": sha256_file(path),
    }


def load_noise_ceiling(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "subject",
        "roi",
        "across_subject_nc",
        "within_subject_nc",
        "n_test_images",
    }
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{path}: missing columns {required - set(frame.columns)}")
    if len(frame) != len(SUBJECTS) * len(ROIS):
        raise RuntimeError(
            f"{path}: expected {len(SUBJECTS) * len(ROIS)} rows, found {len(frame)}"
        )
    if not frame.groupby(["subject", "roi"]).size().eq(1).all():
        raise RuntimeError(f"{path}: duplicate participant/ROI rows")
    return frame


def values_for(
    frame: pd.DataFrame,
    model: str,
    roi: str,
    train_size: int,
) -> pd.Series:
    selected = frame[
        frame["model"].eq(model)
        & frame["roi"].eq(roi)
        & frame["train_size"].eq(train_size)
    ]
    values = selected.set_index("subject")["r"].reindex(SUBJECTS)
    return values


def learning_curve_tests(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    n_boot: int,
) -> pd.DataFrame:
    records: list[dict] = []
    sizes_by_model = {
        "scratch": TRAIN_SIZES,
        "finetuned": TRAIN_SIZES,
        "linear_ensemble": TRAIN_SIZES,
        "average_ensemble": (0,),
    }
    for roi in ROIS:
        gold = values_for(frame, "individual_20k", roi, -1)
        for model, sizes in sizes_by_model.items():
            for size in sizes:
                values = values_for(frame, model, roi, size)
                paired = pd.concat(
                    [values.rename("model"), gold.rename("gold")], axis=1
                ).dropna()
                difference = (
                    paired["model"] - paired["gold"]
                ).to_numpy(dtype=float)
                n_pairs = int(len(difference))
                if n_pairs >= 4:
                    statistic, p_value = exact_wilcoxon(
                        paired["model"].to_numpy(dtype=float),
                        paired["gold"].to_numpy(dtype=float),
                    )
                    ci_low, ci_high = bootstrap_mean_ci(
                        difference, rng, n_boot
                    )
                else:
                    statistic, p_value = float("nan"), float("nan")
                    ci_low, ci_high = float("nan"), float("nan")
                records.append(
                    {
                        "roi": roi,
                        "model": model,
                        "train_size": int(size),
                        "n_pairs": n_pairs,
                        "analysis_status": "tested" if n_pairs >= 4 else "descriptive",
                        "mean_model": float(paired["model"].mean()) if n_pairs else float("nan"),
                        "mean_individual_20k": float(paired["gold"].mean()) if n_pairs else float("nan"),
                        "mean_difference_model_minus_individual": (
                            float(difference.mean()) if n_pairs else float("nan")
                        ),
                        "median_difference_model_minus_individual": (
                            float(np.median(difference)) if n_pairs else float("nan")
                        ),
                        "bootstrap_ci_low": ci_low,
                        "bootstrap_ci_high": ci_high,
                        "wilcoxon_w": statistic,
                        "p_value": p_value,
                        "p_method": "two-sided exact Wilcoxon signed-rank",
                        "rank_biserial": rank_biserial(difference) if n_pairs >= 2 else float("nan"),
                        "n_model_better": int(np.sum(difference > 0)) if n_pairs else 0,
                    }
                )
    tests = pd.DataFrame(records)
    tests["q_fdr_within_roi_model"] = np.nan
    for _, indices in tests.groupby(["roi", "model"]).groups.items():
        subset = tests.loc[indices]
        finite = subset["p_value"].notna()
        if finite.any():
            tests.loc[subset.index[finite], "q_fdr_within_roi_model"] = bh_fdr(
                subset.loc[finite, "p_value"].to_numpy()
            )
    tests["minimum_attainable_exact_p"] = [
        2.0 / (2.0 ** int(n)) if int(n) > 0 else float("nan")
        for n in tests["n_pairs"]
    ]
    return tests


def friedman_tests(
    frame: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    for roi in ROIS:
        columns = []
        for model in MODEL_ORDER:
            size = 300 if model in ("scratch", "finetuned", "linear_ensemble") else (
                -1 if model == "individual_20k" else 0
            )
            columns.append(values_for(frame, model, roi, size).rename(model))
        for model, column in (
            ("across_nc", "across_subject_nc"),
            ("within_nc", "within_subject_nc"),
        ):
            selected = noise_ceiling[
                noise_ceiling["roi"].eq(roi)
            ].set_index("subject")[column].reindex(SUBJECTS)
            columns.append(selected.rename(model))
        wide = pd.concat(columns, axis=1).dropna()
        n_subjects, n_models = wide.shape
        excluded_subjects = [
            subject for subject in SUBJECTS if subject not in wide.index
        ]
        if n_subjects >= 5:
            result = friedmanchisquare(
                *[wide[model].to_numpy() for model in ALL_MODELS]
            )
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
            status = "tested"
        else:
            statistic = float("nan")
            p_value = float("nan")
            status = "descriptive"
        rows.append(
            {
                "roi": roi,
                "test": "Friedman",
                "n_subjects": n_subjects,
                "n_models": n_models,
                "chi_square": statistic,
                "df": n_models - 1,
                "p_value": p_value,
                "kendalls_w": (
                    statistic / (n_subjects * (n_models - 1))
                    if n_subjects and n_models > 1
                    else float("nan")
                ),
                "analysis_status": status,
                "excluded_subjects": ";".join(excluded_subjects),
            }
        )
    tests = pd.DataFrame(rows)
    tests["q_fdr_across_rois"] = np.nan
    finite = tests["p_value"].notna()
    if finite.any():
        tests.loc[finite, "q_fdr_across_rois"] = bh_fdr(
            tests.loc[finite, "p_value"].to_numpy()
        )
    return tests


def posthoc_tests(
    frame: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    rng: np.random.Generator,
    n_boot: int,
) -> pd.DataFrame:
    records: list[dict] = []
    sizes = {
        "individual_20k": -1,
        "scratch": 300,
        "finetuned": 300,
        "linear_ensemble": 300,
        "average_ensemble": 0,
    }
    for roi in ROIS:
        model_values = {
            model: values_for(frame, model, roi, sizes[model])
            for model in MODEL_ORDER
        }
        nc = noise_ceiling[noise_ceiling["roi"].eq(roi)].set_index("subject")
        model_values["across_nc"] = nc["across_subject_nc"].reindex(
            SUBJECTS
        )
        model_values["within_nc"] = nc["within_subject_nc"].reindex(
            SUBJECTS
        )
        for left, right in combinations(ALL_MODELS, 2):
            a = model_values[left]
            b = model_values[right]
            paired = pd.concat(
                [a.rename("a"), b.rename("b")], axis=1
            ).dropna()
            difference = (paired["a"] - paired["b"]).to_numpy(dtype=float)
            n_pairs = len(difference)
            if n_pairs >= 4:
                statistic, p_value = exact_wilcoxon(
                    paired["a"].to_numpy(dtype=float),
                    paired["b"].to_numpy(dtype=float),
                )
                ci_low, ci_high = bootstrap_mean_ci(difference, rng, n_boot)
                status = "tested"
            else:
                statistic, p_value = float("nan"), float("nan")
                ci_low, ci_high = float("nan"), float("nan")
                status = "descriptive"
            records.append(
                {
                    "roi": roi,
                    "model_a": left,
                    "model_b": right,
                    "n_pairs": n_pairs,
                    "analysis_status": status,
                    "mean_a": float(paired["a"].mean()) if n_pairs else float("nan"),
                    "mean_b": float(paired["b"].mean()) if n_pairs else float("nan"),
                    "mean_difference_a_minus_b": (
                        float(difference.mean()) if n_pairs else float("nan")
                    ),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "wilcoxon_w": statistic,
                    "p_value": p_value,
                    "rank_biserial": (
                        rank_biserial(difference) if n_pairs >= 4 else float("nan")
                    ),
                    "n_a_better": int(np.sum(difference > 0)) if n_pairs else 0,
                }
            )
    tests = pd.DataFrame(records)
    tests["q_fdr_within_roi"] = np.nan
    for _, indices in tests.groupby("roi").groups.items():
        subset = tests.loc[indices]
        finite = subset["p_value"].notna()
        if finite.any():
            tests.loc[subset.index[finite], "q_fdr_within_roi"] = bh_fdr(
                subset.loc[finite, "p_value"].to_numpy()
            )
    tests["minimum_attainable_exact_p"] = [
        2.0 / (2.0 ** int(n)) if int(n) > 0 else float("nan")
        for n in tests["n_pairs"]
    ]
    return tests


def conover_posthoc_tests(
    frame: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
) -> pd.DataFrame:
    """Pairwise Conover-Iman tests using the Friedman rank scale and BH FDR."""
    records: list[dict] = []
    sizes = {
        "individual_20k": -1,
        "scratch": 300,
        "finetuned": 300,
        "linear_ensemble": 300,
        "average_ensemble": 0,
    }
    for roi in ROIS:
        model_values = {
            model: values_for(frame, model, roi, sizes[model])
            for model in MODEL_ORDER
        }
        nc = noise_ceiling[noise_ceiling["roi"].eq(roi)].set_index("subject")
        model_values["across_nc"] = nc["across_subject_nc"].reindex(SUBJECTS)
        model_values["within_nc"] = nc["within_subject_nc"].reindex(SUBJECTS)
        wide = pd.concat(
            [model_values[model].rename(model) for model in ALL_MODELS],
            axis=1,
        )
        wide = wide.dropna()
        ranks = np.vstack(
            [rankdata(row, method="average") for row in wide.to_numpy()]
        )
        n_subjects, n_models = ranks.shape
        if n_subjects < 5:
            for left_index, right_index in combinations(range(n_models), 2):
                records.append(
                    {
                        "roi": roi,
                        "model_a": ALL_MODELS[left_index],
                        "model_b": ALL_MODELS[right_index],
                        "mean_a": float(wide.iloc[:, left_index].mean())
                        if len(wide)
                        else float("nan"),
                        "mean_b": float(wide.iloc[:, right_index].mean())
                        if len(wide)
                        else float("nan"),
                        "mean_difference_a_minus_b": float(
                            (
                                wide.iloc[:, left_index]
                                - wide.iloc[:, right_index]
                            ).mean()
                        )
                        if len(wide)
                        else float("nan"),
                        "conover_t": float("nan"),
                        "df": float("nan"),
                        "p_value": float("nan"),
                        "q_fdr_within_roi": float("nan"),
                        "stars": "",
                        "analysis_status": "descriptive",
                    }
                )
            continue
        rank_sums = ranks.sum(axis=0)
        rank_square_sum = float(np.sum(ranks**2))
        pooled_rank_variance = (
            rank_square_sum
            - n_subjects * n_models * (n_models + 1) ** 2 / 4.0
        ) / (n_subjects * n_models - 1)
        degrees_freedom = (n_subjects - 1) * (n_models - 1)
        standard_error = np.sqrt(
            2.0
            * n_subjects
            * pooled_rank_variance
            / ((n_subjects - 1) * (n_models - 1))
        )
        roi_rows = []
        for left_index, right_index in combinations(range(n_models), 2):
            signed_statistic = (
                rank_sums[left_index] - rank_sums[right_index]
            ) / standard_error
            p_value = float(
                2.0
                * student_t.sf(
                    abs(signed_statistic),
                    degrees_freedom,
                )
            )
            roi_rows.append(
                {
                    "roi": roi,
                    "model_a": ALL_MODELS[left_index],
                    "model_b": ALL_MODELS[right_index],
                    "mean_a": float(wide.iloc[:, left_index].mean()),
                    "mean_b": float(wide.iloc[:, right_index].mean()),
                    "mean_difference_a_minus_b": float(
                        (
                            wide.iloc[:, left_index]
                            - wide.iloc[:, right_index]
                        ).mean()
                    ),
                    "conover_t": float(signed_statistic),
                    "df": degrees_freedom,
                    "p_value": p_value,
                    "analysis_status": "tested",
                }
            )
        q_values = bh_fdr([row["p_value"] for row in roi_rows])
        for row, q_value in zip(roi_rows, q_values):
            row["q_fdr_within_roi"] = float(q_value)
            row["stars"] = (
                "****"
                if q_value <= 0.0001
                else "***"
                if q_value <= 0.001
                else "**"
                if q_value <= 0.01
                else "*"
                if q_value <= 0.05
                else ""
            )
            records.append(row)
    return pd.DataFrame(records)


def make_curve_figure(frame: pd.DataFrame, output_stem: Path) -> None:
    figure, axes = plt.subplots(1, len(ROIS), figsize=(12, 3.6), sharey=True)
    for axis, roi in zip(axes, ROIS):
        for model in CURVE_MODELS:
            selected = frame[
                frame["model"].eq(model) & frame["roi"].eq(roi)
            ].groupby("train_size")["r"].agg(["mean", "sem"])
            axis.errorbar(
                selected.index,
                selected["mean"],
                yerr=selected["sem"],
                marker="o",
                label=LABELS[model],
                color=COLORS[model],
            )
        individual = values_for(frame, "individual_20k", roi, -1).mean()
        average = values_for(frame, "average_ensemble", roi, 0).mean()
        axis.axhline(
            individual,
            color=COLORS["individual_20k"],
            linestyle="--",
            label="Individual-20K (mean)",
        )
        axis.axhline(
            average,
            color=COLORS["average_ensemble"],
            linestyle=":",
            label="Average ensemble (mean)",
        )
        axis.set_xscale("log")
        axis.set_title(roi)
        axis.set_xlabel("Training presentations")
        axis.grid(alpha=0.2, linestyle=":")
    axes[0].set_ylabel("Held-out Pearson r")
    axes[0].legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(output_stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def make_friedman_figure(
    frame: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    tests: pd.DataFrame,
    output_stem: Path,
) -> None:
    figure, axes = plt.subplots(1, len(ROIS), figsize=(12, 3.6), sharey=True)
    sizes = {
        "individual_20k": -1,
        "scratch": 300,
        "finetuned": 300,
        "linear_ensemble": 300,
        "average_ensemble": 0,
    }
    nc_columns = {
        "across_nc": "across_subject_nc",
        "within_nc": "within_subject_nc",
    }
    for axis, roi in zip(axes, ROIS):
        means, errors = [], []
        for model in ALL_MODELS:
            if model in MODEL_ORDER:
                values = values_for(frame, model, roi, sizes[model])
            else:
                column = nc_columns[model]
                values = noise_ceiling[
                    noise_ceiling["roi"].eq(roi)
                ].set_index("subject")[column].reindex(SUBJECTS)
            finite = values[np.isfinite(values.to_numpy(dtype=float))]
            means.append(float(finite.mean()) if len(finite) else float("nan"))
            errors.append(
                float(finite.std(ddof=1) / np.sqrt(len(finite)))
                if len(finite) > 1
                else float("nan")
            )
        axis.bar(
            np.arange(len(ALL_MODELS)),
            means,
            yerr=errors,
            capsize=2,
            color=[COLORS[model] for model in ALL_MODELS],
        )
        axis.set_xticks(np.arange(len(ALL_MODELS)))
        axis.set_xticklabels(
            ["Individual", "Scratch", "Finetuned", "Linear", "Average", "Across NC", "Within NC"],
            rotation=35,
            ha="right",
        )
        result = tests[tests["roi"].eq(roi)].iloc[0]
        if result.get("analysis_status", "tested") != "tested":
            axis.set_title(
                f"{roi}: descriptive only (n={result.n_subjects})"
            )
        else:
            axis.set_title(f"{roi}: Friedman p={result.p_value:.4g}")
        axis.grid(axis="y", alpha=0.2, linestyle=":")
    axes[0].set_ylabel("Held-out Pearson r")
    figure.tight_layout()
    figure.savefig(output_stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v1_analysis  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument("--ensemble-status", type=Path, default=None)
    parser.add_argument("--expected-repeats", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()

    v1_analysis.PROJECT = Path.home() / "projects/revision"
    if args.root is None:
        args.root = v1_analysis.results_root(args.scope)
    if args.out_dir is None:
        args.out_dir = args.root / "paper_significance"
    v1_analysis.assert_v1_path(args.root, "root")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    accuracy, repeat_audit = load_accuracy(
        args.root,
        expected_repeats=args.expected_repeats,
        expected_manifest_sha256=v1_analysis.protocol_manifest(args.scope)["manifest_sha256"],
        units_path=args.analysis_units,
        ensemble_status_path=args.ensemble_status,
    )
    external_repeat_audit = audit_external_ensemble(
        args.root,
        expected_repeats=args.expected_repeats,
    )
    isc_repeat_audit = audit_isc_repeats(
        args.root,
        expected_repeats=args.expected_repeats,
    )
    noise_ceiling_path = args.out_dir / "noise_ceiling_subject_values.csv"
    noise_ceiling = load_noise_ceiling(noise_ceiling_path)
    curve_tests = learning_curve_tests(accuracy, rng, args.n_boot)
    friedman = friedman_tests(accuracy, noise_ceiling)
    wilcoxon_sensitivity = posthoc_tests(
        accuracy,
        noise_ceiling,
        rng,
        args.n_boot,
    )
    posthoc = conover_posthoc_tests(accuracy, noise_ceiling)

    csv_options = {"index": False, "float_format": "%.12g"}
    accuracy.to_csv(args.out_dir / "accuracy_subject_values.csv", **csv_options)
    curve_tests.to_csv(args.out_dir / "fig2_curve_wilcoxon.csv", **csv_options)
    friedman.to_csv(args.out_dir / "fig3_friedman.csv", **csv_options)
    posthoc.to_csv(args.out_dir / "fig3_pairwise_posthoc.csv", **csv_options)
    wilcoxon_sensitivity.to_csv(
        args.out_dir / "fig3_pairwise_wilcoxon_sensitivity.csv",
        **csv_options,
    )

    descriptives = (
        accuracy.groupby(["model", "roi", "train_size"], as_index=False)
        .agg(
            mean=("r", "mean"),
            sd=("r", "std"),
            n_subjects=("subject", "nunique"),
            mean_fit_repeat_sd=("r_sd_fits", "mean"),
        )
        .sort_values(["train_size", "model", "roi"])
    )
    descriptives.to_csv(
        args.out_dir / "accuracy_descriptives.csv",
        **csv_options,
    )

    make_curve_figure(accuracy, args.out_dir / "fig2_training_curves")
    make_friedman_figure(
        accuracy,
        noise_ceiling,
        friedman,
        args.out_dir / "fig3_model_comparison",
    )

    metadata = {
        "analysis": "LAION session-z, paper-style significance tests",
        "paired_unit": "participant",
        "rois": list(ROIS),
        "subjects": list(SUBJECTS),
        "training_sizes": list(TRAIN_SIZES),
        "fig2_method": (
            "For each ROI, model and training size, paired two-sided exact "
            "Wilcoxon signed-rank test against individual-20K."
        ),
        "fig3_method": (
            "For each ROI, Friedman omnibus test across five encoding "
            "models and across-/within-subject noise ceilings. Small-data "
            "models use n=300; individual-20K uses all available data and "
            "average ensemble uses zero target presentations. FDR across "
            "the four ROI omnibus tests."
        ),
        "fig3_posthoc_method": (
            "Conover-Iman pairwise tests on the Friedman rank scale, with "
            "BH-FDR within each ROI. Exact paired Wilcoxon results are "
            "retained as a sensitivity analysis."
        ),
        "minimum_attainable_exact_wilcoxon_p": float(
            np.nanmin(curve_tests["minimum_attainable_exact_p"])
        )
        if curve_tests["minimum_attainable_exact_p"].notna().any()
        else float("nan"),
        "minimum_attainable_exact_wilcoxon_p_by_n": {
            str(n): 2.0 / (2.0 ** int(n))
            for n in sorted(curve_tests["n_pairs"].dropna().unique())
        },
        "bootstrap_resamples": args.n_boot,
        "random_seed": args.seed,
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "repeat_audit": repeat_audit,
        "nsd_to_laion_repeat_audit": external_repeat_audit,
        "isc_repeat_audit": isc_repeat_audit,
        "noise_ceiling_included": True,
        "noise_ceiling_path": str(noise_ceiling_path),
        "noise_ceiling_sha256": sha256_file(noise_ceiling_path),
    }
    (args.out_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(metadata)
    print(friedman.to_string(index=False))
    print(curve_tests.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
