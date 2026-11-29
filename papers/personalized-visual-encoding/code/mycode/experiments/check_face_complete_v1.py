#!/usr/bin/env python3
"""Require a complete 5 x 3 face design before face inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import analysis_units  # noqa: E402

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("OFA", "FFA1", "FFA2")


def load_face_status(path: Path) -> dict[tuple[str, str], dict]:
    rows = []
    for subject in SUBJECTS:
        csv_path = path / f"{subject}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        participant_rows = analysis_units.read(csv_path)
        if not participant_rows:
            raise RuntimeError(f"{csv_path}: no analysis_units rows")
        analysis_units.validate(participant_rows, final_only=True)
        rows.extend(participant_rows)
    return {
        (row["subject"], row["target_key"]): row
        for row in rows
    }


def assert_face_complete(status: dict[tuple[str, str], dict]) -> None:
    unavailable = []
    for subject in SUBJECTS:
        for roi in ROIS:
            key = (subject, f"face:{roi}")
            row = status.get(key)
            if row is None:
                unavailable.append(f"{subject}/{key[1]}: missing")
            elif row["analysis_status"] != "eligible":
                unavailable.append(
                    f"{subject}/{key[1]}: {row['analysis_status']} "
                    f"({row.get('reason', '')})"
                )
    if unavailable:
        raise RuntimeError(
            "Face analysis requires all 15 subject x ROI cells eligible; "
            "unavailable cells:\n" + "\n".join(unavailable)
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-units", type=Path, required=True)
    args = parser.parse_args()
    assert_face_complete(load_face_status(args.analysis_units))
    print("Face design complete: all 15 subject x ROI cells are eligible")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
