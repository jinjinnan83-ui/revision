#!/usr/bin/env python3
"""Extract ResNet-50 global-max-pooled features for NSD subject images."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio
import torch
from torchvision.models import ResNet50_Weights, resnet50

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_model(device: torch.device):
    weights = ResNet50_Weights.IMAGENET1K_V1
    backbone = resnet50(weights=weights)
    core = torch.nn.Sequential(*list(backbone.children())[:-2])
    return core.to(device).eval()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nsd-root", type=Path, default=Path("/nfs/z1/zhenlab/NSD")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "projects/revision/data/nsd_preprocessed/features",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    design = sio.loadmat(
        args.nsd_root / "nsddata" / "experiments" / "nsd" / "nsd_expdesign.mat"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    mean = MEAN.to(device)
    std = STD.to(device)

    for subject in args.subjects:
        stimulus_path = (
            args.nsd_root
            / "nsddata_stimuli"
            / "stimuli"
            / "nsd"
            / f"S{subject}_stimuli_227.h5py"
        )
        output_path = args.out_dir / f"S{subject}_resnet50_features.npy"
        id_path = args.out_dir / f"S{subject}_global_image_ids.npy"
        global_ids = design["subjectim"][subject - 1].astype(np.int32)
        np.save(id_path, global_ids)

        with h5py.File(stimulus_path, "r") as stream:
            images = stream["stimuli"]
            if images.shape != (10000, 3, 227, 227):
                raise RuntimeError(f"{stimulus_path}: {images.shape}")
            output = np.lib.format.open_memmap(
                output_path,
                mode="w+",
                dtype=np.float32,
                shape=(len(images), 2048),
            )
            started = time.monotonic()
            with torch.inference_mode():
                for start in range(0, len(images), args.batch_size):
                    stop = min(start + args.batch_size, len(images))
                    batch = torch.from_numpy(images[start:stop]).to(
                        device, dtype=torch.float32
                    )
                    batch = batch.div_(255.0).sub_(mean).div_(std)
                    feature_map = model(batch)
                    output[start:stop] = (
                        feature_map.amax(dim=(2, 3)).cpu().numpy()
                    )
                    if start == 0 or stop == len(images) or (stop // 64) % 20 == 0:
                        log(
                            f"subj{subject:02d}: {stop}/{len(images)} images "
                            f"({time.monotonic() - started:.1f}s)"
                        )
            output.flush()
            del output
        log(f"subj{subject:02d}: features saved to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
