#!/usr/bin/env python3
"""Aggregate per-repeat ISC analyses into the Figure 4 input tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 1.0
    for rank in range(len(p_values), 0, -1):
        index = order[rank - 1]
        running = min(running, p_values[index] * len(p_values) / rank)
        adjusted[index] = running
    return np.clip(adjusted, 0.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat-root", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    pairs = []
    for repeat in range(args.repeats):
        analysis = args.repeat_root / f"rep_{repeat:03d}" / "isc_analysis"
        summary_path = analysis / "isc_summary.csv"
        pair_path = analysis / "isc_pairs.csv"
        if not summary_path.is_file() or not pair_path.is_file():
            raise FileNotFoundError(
                f"missing ISC analysis for repeat {repeat}: {analysis}"
            )
        summary = pd.read_csv(summary_path)
        pair = pd.read_csv(pair_path)
        summary["repeat"] = repeat
        pair["repeat"] = repeat
        summaries.append(summary)
        pairs.append(pair)

    all_summary = pd.concat(summaries, ignore_index=True)
    all_pairs = pd.concat(pairs, ignore_index=True)
    all_summary.to_csv(args.out_dir / "isc_summary_repeats.csv", index=False)

    summary = (
        all_summary.groupby(["model", "label", "train_size"], as_index=False)
        .agg(
            n_repeats=("repeat", "nunique"),
            n_points=("n_points", "mean"),
            accuracy=("accuracy", "mean"),
            consistency_r=("consistency_r", "mean"),
            consistency_sd_repeats=("consistency_r", "std"),
            permutation_p_mean=("permutation_p", "mean"),
            permutation_p_min=("permutation_p", "min"),
            permutation_p_max=("permutation_p", "max"),
            permutation_p=("permutation_p", "median"),
            bootstrap_ci_low=("bootstrap_ci_low", "mean"),
            bootstrap_ci_high=("bootstrap_ci_high", "mean"),
            measured_isc_mean=("measured_isc_mean", "mean"),
            predicted_isc_mean=("predicted_isc_mean", "mean"),
        )
    )
    summary["permutation_p_method"] = "median_of_repeats"
    finite = summary["permutation_p"].notna()
    summary["analysis_status"] = "unavailable"
    summary.loc[finite, "analysis_status"] = "tested"
    summary["fdr_q"] = np.nan
    if finite.any():
        summary.loc[finite, "fdr_q"] = bh_fdr(
            summary.loc[finite, "permutation_p"].to_numpy()
        )
    summary.to_csv(args.out_dir / "isc_summary.csv", index=False)

    pair_summary = (
        all_pairs.groupby(
            ["model", "roi", "pair"], as_index=False
        )
        .agg(
            isc_measurement=("isc_measurement", "mean"),
            isc_prediction=("isc_prediction", "mean"),
            isc_prediction_sd_across_repeats=("isc_prediction", "std"),
        )
    )
    pair_summary.to_csv(args.out_dir / "isc_pairs.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
