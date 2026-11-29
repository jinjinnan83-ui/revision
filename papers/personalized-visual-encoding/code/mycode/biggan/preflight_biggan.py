#!/usr/bin/env python3
"""Validate corrected LAION-to-BigGAN inputs without running BigGAN."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("OFA", "FFA1", "FFA2")
NSD_SUBJECTS = tuple(range(1, 9))


def source_checkpoint(project_root: Path, roi: str, subject: int) -> Path:
    override = os.environ.get("NSD_FACE_CHECKPOINT_ROOT")
    if override:
        root = Path(override)
    elif roi == "FFA1":
        root = project_root / "results/nsd_individual20k/checkpoints"
    else:
        root = project_root / "results/nsd_individual20k_face_rois/checkpoints"
    return root / f"S{subject}" / roi / (
        f"best_resnet50_{roi}_individual_linear.pth.tar"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects/revision",
    )
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=None,
        help=(
            "Face-ensemble analysis directory. Defaults to the "
            "nonholdout-normalized session-z results."
        ),
    )
    args = parser.parse_args()
    root = args.project_root
    analysis_root = args.analysis_root or (
        root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
    )

    model_dir = root / "models/biggan-deep-256"
    required_model_files = (
        model_dir / "config.json",
        model_dir / "imagenet_classes.json",
        model_dir / "pytorch_model.bin",
    )
    missing = [str(path) for path in required_model_files if not path.is_file()]

    metadata_path = analysis_root / "run_metadata.json"
    if not metadata_path.is_file():
        missing.append(str(metadata_path))
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {
            "normalization": "per subject x ROI x session z-score",
            "normalization_mode": "nonholdout_faces",
            "heldout_faces_excluded": True,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise RuntimeError(
                    f"{metadata_path}: {key}={metadata.get(key)!r}, "
                    f"expected {value!r}"
                )

    n_source_checkpoints = 0
    for subject in SUBJECTS:
        fit_path = (
            analysis_root
            / "fits"
            / f"{subject}_face_ensemble.npz"
        )
        if not fit_path.is_file():
            missing.append(str(fit_path))
            continue
        fit = np.load(fit_path, allow_pickle=True)
        roi_names = fit["roi_names"].astype(str).tolist()
        coefficients = np.asarray(fit["coefficients"])
        intercepts = np.asarray(fit["intercepts"])
        if roi_names != list(ROIS):
            raise RuntimeError(f"{fit_path}: unexpected ROIs {roi_names}")
        if coefficients.shape != (len(ROIS), len(NSD_SUBJECTS)):
            raise RuntimeError(
                f"{fit_path}: unexpected coefficients shape {coefficients.shape}"
            )
        if intercepts.shape != (len(ROIS),):
            raise RuntimeError(
                f"{fit_path}: unexpected intercepts shape {intercepts.shape}"
            )
        if not np.isfinite(coefficients).all() or not np.isfinite(intercepts).all():
            raise RuntimeError(f"{fit_path}: non-finite fit parameters")

    for roi in ROIS:
        for subject in NSD_SUBJECTS:
            path = source_checkpoint(root, roi, subject)
            if not path.is_file():
                missing.append(str(path))
            else:
                n_source_checkpoints += 1

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing)
        )

    print("BigGAN preflight: PASS")
    print(f"Corrected OLS fits: {len(SUBJECTS) * len(ROIS)}/15")
    print(f"NSD source checkpoints: {n_source_checkpoints}/24")
    print(f"BigGAN model files: {len(required_model_files)}/3")
    print(f"Results root: {analysis_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
