#!/usr/bin/env python3
"""Compute participant-level noise ceilings for LAION session-z responses.

The test-image targets use the same deterministic two-presentation selection
as exp_scratch_model.build_data(). The within-participant ceiling correlates
that target with one additional, distinct presentation of the same image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("V1v", "FFA1", "EBA", "PPA")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_arrays(
    subject: str,
    response_dir: Path,
    metadata_path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    data = np.load(response_dir / f"{subject}.npz", allow_pickle=True)
    labels = np.asarray(data["image_label"]).astype(str)
    responses = np.asarray(data["responses"], dtype=np.float64)
    uniq, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse)
    trials_of = {
        image_index: np.flatnonzero(inverse == image_index)
        for image_index in range(len(uniq))
    }
    metadata = pd.read_csv(metadata_path)
    shared = set(
        metadata.loc[
            metadata["unique_or_shared"].eq("shared"), "image_name"
        ].astype(str)
    )
    is_shared = np.array([name in shared for name in uniq])
    test_images = np.flatnonzero(is_shared & (counts >= 2))
    rng = np.random.default_rng(0)
    test_trials = np.array(
        [
            rng.choice(trials_of[image_index], size=2, replace=False)
            for image_index in test_images
        ]
    )
    return uniq[test_images].tolist(), responses, test_images, test_trials, trials_of


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v1_analysis  # noqa: E402
from common import analysis_units  # noqa: E402


def assemble_noise_rows(
    subjects: tuple[str, ...],
    rois: tuple[str, ...],
    targets: dict[str, np.ndarray],
    within_by_subject: dict[str, dict[str, float]],
    status_by_target: dict[tuple[str, str], dict],
    active_by_roi: dict[str, list[str]],
) -> pd.DataFrame:
    rows = []
    for subject in subjects:
        for roi_index, roi in enumerate(rois):
            status = status_by_target[(subject, f"main:{roi}")]["analysis_status"]
            if status != "eligible" or len(active_by_roi[roi]) < 2:
                rows.append(
                    {
                        "subject": subject,
                        "roi": roi,
                        "across_subject_nc": np.nan,
                        "within_subject_nc": np.nan,
                        "n_test_images": len(targets[subject][roi_index]),
                        "analysis_status": status,
                        "n_other_subjects": max(
                            len(active_by_roi[roi]) - 1,
                            0,
                        ),
                    }
                )
                continue
            target = targets[subject][roi_index]
            others = [
                targets[other][roi_index]
                for other in active_by_roi[roi]
                if other != subject
            ]
            across_r = float(
                pearsonr(target, np.mean(others, axis=0)).statistic
            )
            within_r = within_by_subject[subject][roi]
            rows.append(
                {
                    "subject": subject,
                    "roi": roi,
                    "across_subject_nc": across_r,
                    "within_subject_nc": within_r,
                    "n_test_images": len(target),
                    "analysis_status": status,
                    "n_other_subjects": len(others),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--variant", default=v1_analysis.DEFAULT_VARIANT)
    parser.add_argument("--response-dir", type=Path, default=None)
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/nfs/z1/zhenlab/LAION-fMRI")
        / "stimuli"
        / "task-images_metadata.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    if args.response_dir is None:
        args.response_dir = v1_analysis.response_dir(args.scope, args.variant)
    if args.out_dir is None:
        args.out_dir = v1_analysis.results_root(args.scope) / "paper_significance"
    if args.analysis_units is None:
        args.analysis_units = v1_analysis.scope_root(args.scope) / "analysis_units"
    v1_analysis.assert_v1_path(args.response_dir, "response_dir")
    v1_analysis.assert_v1_path(args.analysis_units, "analysis_units")
    v1_analysis.assert_v1_path(args.out_dir, "out_dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    unit_rows = analysis_units.read_path(args.analysis_units)
    status_by_target = {
        (row["subject"], row["target_key"]): row for row in unit_rows
    }
    active_by_roi = {}
    for roi in ROIS:
        active_by_roi[roi] = []
        for subject in SUBJECTS:
            row = status_by_target.get((subject, f"main:{roi}"))
            if row is None:
                raise RuntimeError(
                    f"analysis_units is missing {subject}/main:{roi}"
                )
            if row["analysis_status"] == "eligible":
                active_by_roi[roi].append(subject)

    targets: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    reference_images: list[str] | None = None
    for subject_index, subject in enumerate(SUBJECTS):
        image_names, responses, test_images, test_trials, trials_of = test_arrays(
            subject,
            args.response_dir,
            args.metadata,
        )
        npz_path = args.response_dir / f"{subject}.npz"
        with np.load(npz_path, allow_pickle=True) as data:
            rois = np.asarray(data["roi_names"]).astype(str).tolist()
        if reference_images is None:
            reference_images = image_names
        elif image_names != reference_images:
            raise RuntimeError(f"{subject}: test image order differs from other subjects")

        subject_targets = np.empty((len(ROIS), len(test_images)), dtype=np.float64)
        subject_metadata = {"within_pairs": {}}
        for roi_index, roi in enumerate(ROIS):
            status = status_by_target[(subject, f"main:{roi}")]["analysis_status"]
            if status != "eligible":
                subject_targets[roi_index] = np.nan
                subject_metadata["within_pairs"][roi] = float("nan")
                continue
            response_roi = responses[:, rois.index(roi)]
            target = response_roi[test_trials].mean(axis=1)
            subject_targets[roi_index] = target
            rng = np.random.default_rng(
                args.seed + 1000 * subject_index + roi_index
            )
            third_trials = []
            for image_index, selected_pair in zip(test_images, test_trials):
                available = np.setdiff1d(
                    trials_of[int(image_index)],
                    selected_pair,
                    assume_unique=False,
                )
                if len(available) == 0:
                    raise RuntimeError(
                        f"{subject}/{roi}/{reference_images[image_index]}: "
                        "no third presentation"
                    )
                third_trials.append(int(rng.choice(available)))
            third_trials_array = np.asarray(third_trials, dtype=np.int64)
            within_r = float(
                pearsonr(target, response_roi[third_trials_array]).statistic
            )
            subject_metadata["within_pairs"][roi] = within_r
        metadata[subject] = subject_metadata
        targets[subject] = subject_targets

    output = assemble_noise_rows(
        SUBJECTS,
        ROIS,
        targets,
        {
            subject: metadata[subject]["within_pairs"]
            for subject in SUBJECTS
        },
        status_by_target,
        active_by_roi,
    )
    output.to_csv(
        args.out_dir / "noise_ceiling_subject_values.csv",
        index=False,
        float_format="%.12g",
    )
    summary_rows = []
    for roi in ROIS:
        subset = output[output["roi"].eq(roi)]
        across = subset["across_subject_nc"].dropna()
        within = subset["within_subject_nc"].dropna()
        summary_rows.append(
            {
                "roi": roi,
                "across_subject_nc_mean": across.mean(),
                "across_subject_nc_sd": across.std(),
                "within_subject_nc_mean": within.mean(),
                "within_subject_nc_sd": within.std(),
                "n_subjects": int(
                    subset["analysis_status"].eq("eligible").sum()
                ),
                "n_finite_across": int(len(across)),
                "n_finite_within": int(len(within)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        args.out_dir / "noise_ceiling_summary.csv",
        index=False,
        float_format="%.12g",
    )
    audit = {
        "definition": {
            "across_subject": (
                "Pearson r between the participant's measured test target "
                "and the mean measured target of the other four participants"
            ),
            "within_subject": (
                "Pearson r between the mean of the same two presentations "
                "used for the model target and one additional distinct "
                "presentation of each test image"
            ),
        },
        "response_dir": str(args.response_dir),
        "metadata_path": str(args.metadata),
        "response_sha256": {
            subject: sha256_file(args.response_dir / f"{subject}.npz")
            for subject in SUBJECTS
        },
        "seed": args.seed,
        "subjects": list(SUBJECTS),
        "rois": list(ROIS),
        "analysis_units": str(args.analysis_units),
        "active_subjects_by_roi": active_by_roi,
        "n_test_images": int(len(reference_images or [])),
    }
    (args.out_dir / "noise_ceiling_metadata.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
