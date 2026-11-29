"""Model-agnostic adapter for NeuroGen-style BigGAN latent optimization.

The BigGAN weights and generator are frozen. Only the noise vector ``z`` is
updated so that the supplied encoding model gives a higher predicted response.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from pytorch_pretrained_biggan import (
    BigGAN,
    one_hot_from_int,
    truncated_noise_sample,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


@dataclass
class NeuroGenResult:
    full_image: torch.Tensor
    cropped_image: torch.Tensor
    encoder_input: torch.Tensor
    z: torch.Tensor
    class_id: int
    best_step: int
    best_score: float
    losses: list[float]


def load_biggan(model_dir: str | Path, device: torch.device) -> BigGAN:
    """Load local pretrained weights and freeze the generator."""
    model = BigGAN.from_pretrained(str(model_dir))
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def center_crop_256_to_227(image: torch.Tensor) -> torch.Tensor:
    """Center-crop a 256x256 image tensor to the ResNet training resolution."""
    if image.shape[-2:] != (256, 256):
        raise ValueError(f"Expected 256x256 input, got {tuple(image.shape[-2:])}")
    start = (256 - 227) // 2
    return image[..., start : start + 227, start : start + 227]


def prepare_encoder_input(
    generated_image: torch.Tensor,
    input_mode: str = "imagenet",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert BigGAN's [-1, 1] output to the encoder's expected input."""
    image_01 = ((generated_image + 1.0) / 2.0).clamp(0.0, 1.0)
    cropped = center_crop_256_to_227(image_01)
    if input_mode == "zero_one":
        encoder_input = cropped
    elif input_mode == "imagenet":
        mean = IMAGENET_MEAN.to(cropped.device, cropped.dtype)
        std = IMAGENET_STD.to(cropped.device, cropped.dtype)
        encoder_input = (cropped - mean) / std
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")
    return image_01, encoder_input


def optimize_classes(
    generator: BigGAN,
    predictor: Callable[[torch.Tensor], torch.Tensor],
    class_ids: list[int],
    *,
    steps: int = 1000,
    lr: float = 0.01,
    weight_decay: float = 0.001,
    truncation: float = 0.1,
    seed: int = 0,
    target_index: int = 0,
    input_mode: str = "imagenet",
    device: torch.device | str = "cuda",
) -> list[NeuroGenResult]:
    """Maximize one ROI prediction for several classes in one batch."""
    if not class_ids:
        raise ValueError("class_ids must not be empty")
    device = torch.device(device)
    generator.eval()
    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    noise = truncated_noise_sample(
        batch_size=len(class_ids),
        truncation=truncation,
        seed=seed,
    )
    z = torch.tensor(noise, dtype=torch.float32, device=device, requires_grad=True)
    class_vector = torch.tensor(
        one_hot_from_int(class_ids, batch_size=len(class_ids)),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam([z], lr=lr)

    best_scores = [float("-inf")] * len(class_ids)
    best_steps = [-1] * len(class_ids)
    best_full_images: list[torch.Tensor | None] = [None] * len(class_ids)
    best_cropped_images: list[torch.Tensor | None] = [None] * len(class_ids)
    best_encoder_inputs: list[torch.Tensor | None] = [None] * len(class_ids)
    best_zs: list[torch.Tensor | None] = [None] * len(class_ids)
    losses: list[list[float]] = [[] for _ in class_ids]

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        generated = generator(z, class_vector, truncation)
        full_image, encoder_input = prepare_encoder_input(generated, input_mode)
        prediction = predictor(encoder_input)
        score = prediction.reshape(prediction.shape[0], -1)[:, target_index]
        loss = -score.mean() + weight_decay * torch.sum(z**2)
        loss.backward()
        optimizer.step()

        detached_scores = score.detach().cpu()
        detached_z = z.detach().cpu()
        for index in range(len(class_ids)):
            step_loss = (
                -detached_scores[index].item()
                + weight_decay * torch.sum(detached_z[index] ** 2).item()
            )
            losses[index].append(float(step_loss))
        with torch.no_grad():
            updated = generator(z, class_vector, truncation)
            updated_full, updated_input = prepare_encoder_input(updated, input_mode)
            current_scores = predictor(updated_input).reshape(-1).cpu()
        for index in range(len(class_ids)):
            current_score = float(current_scores[index])
            if current_score > best_scores[index]:
                best_scores[index] = current_score
                best_steps[index] = step
                best_full_images[index] = updated_full[index].detach().clone()
                best_cropped_images[index] = center_crop_256_to_227(
                    updated_full[index]
                ).detach().clone()
                best_encoder_inputs[index] = updated_input[index].detach().clone()
                best_zs[index] = z[index : index + 1].detach().clone()

    if any(value is None for value in best_zs):
        raise RuntimeError("Optimization produced no valid state")
    return [
        NeuroGenResult(
            full_image=best_full_images[index],
            cropped_image=best_cropped_images[index],
            encoder_input=best_encoder_inputs[index],
            z=best_zs[index],
            class_id=class_id,
            best_step=best_steps[index],
            best_score=best_scores[index],
            losses=losses[index],
        )
        for index, class_id in enumerate(class_ids)
    ]


def optimize_class(
    generator: BigGAN,
    predictor: Callable[[torch.Tensor], torch.Tensor],
    class_id: int,
    **kwargs,
) -> NeuroGenResult:
    """Single-class compatibility wrapper around ``optimize_classes``."""
    return optimize_classes(generator, predictor, [class_id], **kwargs)[0]


def save_image(image: torch.Tensor, path: str | Path) -> None:
    """Save a CHW tensor in [0, 1] as an image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (
        image.detach()
        .clamp(0.0, 1.0)
        .mul(255)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    Image.fromarray(array).save(path)


def save_run(result: NeuroGenResult, output_dir: str | Path) -> None:
    """Save the best image, noise vector, score, and optimization trace."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_image(result.full_image, output_dir / "best_image.png")
    save_image(result.cropped_image, output_dir / "best_image_227.png")
    np.save(output_dir / "best_z.npy", result.z.detach().cpu().numpy())
    np.save(output_dir / "losses.npy", np.asarray(result.losses))
    (output_dir / "metrics.txt").write_text(
        f"class_id={result.class_id}\n"
        f"best_step={result.best_step}\n"
        f"best_score={result.best_score:.8f}\n",
        encoding="utf-8",
    )
