#!/usr/bin/env python3
"""Aggregate the required manual face labels for BigGAN top-10 images.

The generated-image category is a manual judgment.  This script intentionally
does not infer it from filenames or class names; an explicit labels CSV is
required so the Figure 5 counts remain auditable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("OFA", "FFA1", "FFA2")
LABELS = ("animal_face", "human_face", "other_or_mixed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.labels.is_file():
        rows = []
        for subject in SUBJECTS:
            for roi in ROIS:
                summary_path = (
                    args.generated_dir / f"{subject}_{roi}" / "generation_summary.csv"
                )
                if not summary_path.is_file():
                    raise FileNotFoundError(summary_path)
                generated = pd.read_csv(summary_path)
                for row in generated[["rank", "class_id"]].itertuples(index=False):
                    rows.append(
                        {
                            "subject": subject,
                            "roi": roi,
                            "rank": int(row.rank),
                            "class_id": int(row.class_id),
                            "label": "",
                        }
                    )
        template = args.labels.with_name(
            args.labels.stem + "_template.csv"
        )
        pd.DataFrame(rows).to_csv(template, index=False)
        raise FileNotFoundError(
            f"manual labels are required; a template was written to {template}"
        )

    labels = pd.read_csv(args.labels)
    required = {"subject", "roi", "rank", "class_id", "label"}
    if not required.issubset(labels.columns):
        raise RuntimeError(
            f"{args.labels}: missing columns {sorted(required - set(labels.columns))}"
        )
    if not labels["label"].isin(LABELS).all():
        raise RuntimeError(
            f"{args.labels}: labels must be one of {LABELS}"
        )
    if labels.duplicated(["subject", "roi", "rank", "class_id"]).any():
        raise RuntimeError(f"{args.labels}: duplicate generated-image labels")

    rows = []
    for subject in SUBJECTS:
        for roi in ROIS:
            summary_path = (
                args.generated_dir / f"{subject}_{roi}" / "generation_summary.csv"
            )
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            generated = pd.read_csv(summary_path)
            selected = labels[
                labels["subject"].eq(subject) & labels["roi"].eq(roi)
            ].copy()
            key = ["rank", "class_id"]
            merged = generated[key].merge(selected[key + ["label"]], on=key, how="left")
            if len(merged) != 10 or merged["label"].isna().any():
                raise RuntimeError(
                    f"{subject}/{roi}: expected exactly 10 labeled generated images"
                )
            rows.append(
                {
                    "roi": roi,
                    "subject": subject,
                    "animal_face": int((merged["label"] == "animal_face").sum()),
                    "human_face": int((merged["label"] == "human_face").sum()),
                    "other_or_mixed": int((merged["label"] == "other_or_mixed").sum()),
                }
            )

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(output.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
