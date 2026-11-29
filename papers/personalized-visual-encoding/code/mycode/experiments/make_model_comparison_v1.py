#!/usr/bin/env python3
"""Produce the model-comparison table consumed by the NSD->LAION figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.accuracy)
    required = {"subject", "roi", "model", "train_size", "r"}
    if not required.issubset(frame.columns):
        raise RuntimeError(
            f"{args.accuracy}: missing columns {sorted(required - set(frame.columns))}"
        )
    renamed = frame.copy()
    renamed["model"] = renamed["model"].map(
        {
            "individual_20k": "individual",
            "average_ensemble": "average",
        }
    ).fillna(renamed["model"])
    output = (
        renamed.groupby(["roi", "train_size", "model"], as_index=False)
        .agg(
            r_mean=("r", "mean"),
            r_sd=("r", "std"),
            n_subjects=("subject", "nunique"),
        )
        .sort_values(["roi", "model", "train_size"])
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out_dir / "comparison_table.csv", index=False)
    print(output.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
