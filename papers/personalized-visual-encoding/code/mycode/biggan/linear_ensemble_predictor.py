"""Differentiable LAION linear ensemble wrapped for NeuroGen generation."""

from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


def source_checkpoint(project_root: Path, roi: str, subject: int) -> Path:
    override = os.environ.get("NSD_FACE_CHECKPOINT_ROOT")
    if override:
        root = Path(override)
    elif roi == "FFA1":
        root = project_root / "results/nsd_individual20k/checkpoints"
    else:
        root = project_root / "results/nsd_individual20k_face_rois/checkpoints"
    return (
        root
        / f"S{subject}"
        / roi
        / f"best_resnet50_{roi}_individual_linear.pth.tar"
    )


def build_source_model(source_dir: Path, device: torch.device) -> nn.Module:
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    from models import Encoder, FeatCore, SimpleLinear

    core = FeatCore(pretrained=False, finetune=True)
    readout = SimpleLinear(core(torch.randn(1, 3, 256, 256)).size()[1:], 1)
    return Encoder(core, readout).to(device)


class FaceLinearEnsemblePredictor(nn.Module):
    """Frozen NSD source models plus target-specific OLS coefficients."""

    def __init__(
        self,
        project_root: str | Path,
        subject: str,
        roi: str,
        device: torch.device | str,
        fit_path: str | Path | None = None,
    ):
        super().__init__()
        self.project_root = Path(project_root)
        self.subject = subject
        self.roi = roi
        self.device = torch.device(device)

        fit_path = fit_path or (
            self.project_root
            / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm/fits"
            / f"{subject}_face_ensemble.npz"
        )
        fit_path = Path(fit_path)
        if not fit_path.is_file():
            raise FileNotFoundError(f"Missing fitted ensemble: {fit_path}")
        fit = np.load(fit_path, allow_pickle=True)
        roi_names = fit["roi_names"].astype(str).tolist()
        source_subjects = fit["source_subjects"].astype(int).tolist()
        if roi not in roi_names:
            raise ValueError(f"{fit_path}: ROI {roi} not found")
        roi_index = roi_names.index(roi)
        coefficients_array = np.asarray(fit["coefficients"], dtype=np.float64)
        intercepts_array = np.asarray(fit["intercepts"], dtype=np.float64)
        expected_shape = (len(roi_names), len(source_subjects))
        if coefficients_array.shape != expected_shape:
            raise ValueError(
                f"{fit_path}: coefficients have shape "
                f"{coefficients_array.shape}, expected {expected_shape}"
            )
        if intercepts_array.shape != (len(roi_names),):
            raise ValueError(
                f"{fit_path}: intercepts have shape "
                f"{intercepts_array.shape}, expected {(len(roi_names),)}"
            )
        if not np.isfinite(coefficients_array).all():
            raise ValueError(f"{fit_path}: non-finite ensemble coefficients")
        if not np.isfinite(intercepts_array).all():
            raise ValueError(f"{fit_path}: non-finite ensemble intercepts")

        coefficients = torch.tensor(
            coefficients_array[roi_index],
            dtype=torch.float32,
            device=self.device,
        )
        intercept = torch.tensor(
            [intercepts_array[roi_index]],
            dtype=torch.float32,
            device=self.device,
        )
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("intercept", intercept)
        self.source_subjects = source_subjects

        source_dir = self.project_root / "code/source_code"
        models = []
        for source_subject in source_subjects:
            path = source_checkpoint(self.project_root, roi, source_subject)
            model = build_source_model(source_dir, self.device)
            checkpoint = torch.load(
                path,
                map_location=self.device,
                weights_only=False,
            )
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            models.append(model)
        self.source_models = nn.ModuleList(models)

    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        source_predictions = torch.cat(
            [model(image_batch) for model in self.source_models],
            dim=1,
        )
        return source_predictions @ self.coefficients[:, None] + self.intercept
