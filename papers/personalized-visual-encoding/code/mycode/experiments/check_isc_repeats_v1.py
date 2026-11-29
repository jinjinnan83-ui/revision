#!/usr/bin/env python3
"""Fail early unless every eligible ISC repeat checkpoint is present."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import analysis_units

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("V1v", "FFA1", "EBA", "PPA")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat-root", type=Path, required=True)
    parser.add_argument("--analysis-units", type=Path, required=True)
    parser.add_argument("--individual-dir", type=Path, default=None)
    parser.add_argument("--ensemble-status", type=Path, default=None)
    parser.add_argument("--ensemble-parameters", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    results_root = args.repeat_root.parent
    individual_dir = args.individual_dir or results_root / "individual20k/preds"
    ensemble_status = (
        args.ensemble_status
        or results_root / "ensemble/ensemble_status.csv"
    )
    ensemble_parameters = (
        args.ensemble_parameters
        or results_root / "ensemble/parameters"
    )
    missing = []
    unit_errors = []
    ensemble_unavailable = set()
    if not ensemble_status.is_file():
        unit_errors.append(f"missing ensemble status: {ensemble_status}")
    else:
        status_frame = pd.read_csv(ensemble_status)
        required = {"subject", "roi", "status", "reason", "n_sources"}
        if not required.issubset(status_frame.columns):
            unit_errors.append(
                f"{ensemble_status}: missing columns "
                f"{sorted(required - set(status_frame.columns))}"
            )
        elif status_frame.duplicated(["subject", "roi"]).any():
            unit_errors.append(
                f"{ensemble_status}: duplicate subject/ROI status rows"
            )
        else:
            ensemble_unavailable = {
                (str(row.subject), str(row.roi))
                for row in status_frame.itertuples()
                if str(row.status) != "available"
            }
    status = {}
    for subject in SUBJECTS:
        path = args.analysis_units / f"{subject}.csv"
        if not path.is_file():
            unit_errors.append(f"missing analysis units: {path}")
            continue
        rows = analysis_units.read(path)
        if not rows:
            unit_errors.append(f"no analysis_units rows: {path}")
            continue
        analysis_units.validate(rows, final_only=True)
        for row in rows:
            status[(subject, row["target_key"])] = row
    for repeat in range(args.repeats):
        for subject in SUBJECTS:
            for roi in ROIS:
                row = status.get((subject, f"main:{roi}"))
                if row is None:
                    unit_errors.append(
                        f"analysis_units missing {subject}/main:{roi}"
                    )
                    continue
                if row is not None and row["analysis_status"] != "eligible":
                    continue
                base = args.repeat_root / f"rep_{repeat:03d}"
                for path in (
                    individual_dir / f"pred_{subject}_{roi}.npy",
                    individual_dir / f"pred_{subject}_{roi}.json",
                ):
                    if not path.is_file():
                        missing.append(str(path))
                if (subject, roi) not in ensemble_unavailable:
                    parameter = ensemble_parameters / f"{subject}_{roi}.npz"
                    if not parameter.is_file():
                        missing.append(str(parameter))
                for family, suffix in (
                    ("scratch", "imagenet"),
                    ("finetuned", "finetuned"),
                ):
                    ckpt = base / family / f"ckpt_{subject}_{roi}_{suffix}.pt"
                    if not ckpt.is_file():
                        missing.append(str(ckpt))
    if unit_errors or missing:
        print("ISC repeats are incomplete:")
        print("\n".join(unit_errors + [f"missing checkpoint: {path}" for path in missing]))
        return 10
    print("ISC repeats ready: all eligible checkpoints present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
