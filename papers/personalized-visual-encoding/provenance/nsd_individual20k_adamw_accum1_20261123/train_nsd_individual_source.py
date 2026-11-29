#!/usr/bin/env python3
"""Train NSD individual-20K models using the released source implementation."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROI_ORDER = ("V1v", "FFA1", "EBA", "PPA", "OFA", "FFA2")


class IndexedImageDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        rows: np.ndarray,
        responses: np.ndarray,
    ):
        self.images = images
        self.rows = np.asarray(rows, dtype=np.int64)
        self.responses = np.asarray(responses, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = torch.from_numpy(
            np.array(self.images[self.rows[index]], dtype=np.float32, copy=True)
        ).div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std
        target = torch.from_numpy(self.responses[index])
        return image, target


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def train_one(
    subject: int,
    roi: str,
    gpu: int,
    prepared_dir: Path,
    features_dir: Path,
    source_dir: Path,
    output_dir: Path,
    standardize_target: bool,
    optimizer_name: str,
    accumulate_gradient: int,
):
    sys.path.insert(0, str(source_dir))
    from models import Encoder, FeatCore, SimpleLinear
    from usefuncs import (
        compute_predictions,
        compute_scores,
        full_objective,
        masked_MSEloss,
        save_checkpoint,
    )

    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    torch.manual_seed(42 + subject * 10 + ROI_ORDER.index(roi))
    np.random.seed(42 + subject * 10 + ROI_ORDER.index(roi))

    result_dir = output_dir / "results"
    checkpoint_root = output_dir / "checkpoints"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"S{subject}_{roi}.csv"
    if result_path.exists():
        log(f"skip existing {result_path}")
        return

    split_data = np.load(
        prepared_dir / f"S{subject}_splits.npz"
    )
    train_resp = np.load(
        prepared_dir / f"S{subject}_train_responses.npy",
        allow_pickle=True,
    ).tolist()[roi]
    val_resp = np.load(
        prepared_dir / f"S{subject}_val_responses.npy",
        allow_pickle=True,
    ).tolist()[roi]
    test_resp = np.load(
        prepared_dir / f"S{subject}_test_responses.npy",
        allow_pickle=True,
    ).tolist()[roi]
    target_mean = None
    target_std = None
    if standardize_target:
        train_values = np.asarray(train_resp, dtype=np.float64).reshape(-1)
        target_mean = float(train_values.mean())
        target_std = float(train_values.std(ddof=0))
        if not np.isfinite(target_std) or target_std == 0:
            raise RuntimeError(
                f"S{subject}/{roi}: invalid target SD {target_std}"
            )
        train_resp = (
            np.asarray(train_resp, dtype=np.float32) - target_mean
        ) / target_std
        val_resp = (
            np.asarray(val_resp, dtype=np.float32) - target_mean
        ) / target_std
        test_resp = (
            np.asarray(test_resp, dtype=np.float32) - target_mean
        ) / target_std

    stimulus_path = (
        Path("/nfs/z1/zhenlab/NSD")
        / "nsddata_stimuli"
        / "stimuli"
        / "nsd"
        / f"S{subject}_stimuli_227.h5py"
    )
    with h5py.File(stimulus_path, "r") as stream:
        images = stream["stimuli"][:]

    train_set = IndexedImageDataset(
        images, split_data["train_feature_rows"], train_resp
    )
    val_set = IndexedImageDataset(
        images, split_data["val_feature_rows"], val_resp
    )
    test_set = IndexedImageDataset(
        images, split_data["test_feature_rows"], test_resp
    )
    common = dict(batch_size=32, num_workers=6, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    # These calls and settings mirror source_code/individual_model.py.
    core = FeatCore(pretrained=True, finetune=True)
    readout = SimpleLinear(core(torch.randn(1, 3, 256, 256)).size()[1:], 1)
    model = Encoder(core, readout).to(device)

    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name]
    optimizer = optimizer_class(
        model.parameters(), lr=1e-4, weight_decay=0.01 if optimizer_name == "adamw" else 0.0
    )
    criterion = masked_MSEloss
    best_corr = -1.0
    patience = 20
    iter_tracker = 0
    n_epochs = 100
    iteration = 0
    best_epoch = 0
    started = time.monotonic()
    model_dir = checkpoint_root / f"S{subject}" / roi
    model_dir.mkdir(parents=True, exist_ok=True)
    model_base = f"resnet50_{roi}_individual_linear"

    log(
        f"S{subject} {roi}: train={len(train_set)} val={len(val_set)} "
        f"test={len(test_set)} images={images.shape} optimizer={optimizer_name} "
        f"lr=0.0001 weight_decay={optimizer.param_groups[0]['weight_decay']} "
        f"batch_size=32 accumulation={accumulate_gradient}"
    )
    optimizer.zero_grad()
    for epoch in range(n_epochs):
        model.train()
        for x_batch, y_batch in train_loader:
            objective = full_objective(
                model,
                x_batch.to(device).float(),
                y_batch.to(device).float(),
                criterion,
            )
            objective.backward()
            iteration += 1
            if iteration % accumulate_gradient == accumulate_gradient - 1:
                optimizer.step()
                optimizer.zero_grad()

            if iteration % 100 == 0:
                model.eval()
                true, preds = compute_predictions(
                    val_loader, model, return_lag=False
                )
                val_corr = compute_scores(true, preds)
                model.train()
                is_best = val_corr >= best_corr
                log(
                    f"S{subject} {roi}: epoch={epoch + 1} "
                    f"iter={iteration} val_r={val_corr:.4f} "
                    f"loss={objective.item():.5f}"
                )
                if is_best:
                    best_corr = float(val_corr)
                    best_epoch = epoch + 1
                    iter_tracker = 0
                    save_checkpoint(
                        {
                            "epoch": epoch + 1,
                            "iteration": iteration,
                            "state_dict": model.state_dict(),
                            "optim_dict": optimizer.state_dict(),
                            "optimizer": optimizer_name,
                            "accumulation": accumulate_gradient,
                        },
                        is_best=True,
                        checkpoint=str(model_dir),
                        model_str=model_base,
                    )
                else:
                    iter_tracker += 1
                    if iter_tracker == patience:
                        break
        if iter_tracker == patience:
            break

    best_path = model_dir / f"best_{model_base}.pth.tar"
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    val_true, val_pred = compute_predictions(val_loader, model)
    test_true, test_pred = compute_predictions(test_loader, model)
    final_val = compute_scores(val_true, val_pred)
    final_test = compute_scores(test_true, test_pred)
    elapsed = time.monotonic() - started
    row = {
        "subject": subject,
        "roi": roi,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
        "best_epoch": best_epoch,
        "best_val_r": best_corr,
        "final_val_r": final_val,
        "test_r": final_test,
        "iteration": iteration,
        "seconds": elapsed,
        "optimizer": optimizer_name,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "batch_size": 32,
        "accumulation": accumulate_gradient,
        "target_normalization": (
            "train_pool_zscore" if standardize_target else "none"
        ),
        "target_mean": target_mean,
        "target_std": target_std,
    }
    with open(result_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    log(
        f"S{subject} {roi}: best_val={best_corr:.4f} "
        f"test={final_test:.4f} epoch={best_epoch} time={elapsed / 60:.1f}m"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", required=True)
    parser.add_argument(
        "--rois",
        nargs="+",
        default=["V1v", "FFA1", "EBA", "PPA"],
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument(
        "--standardize-target",
        action="store_true",
        help="Z-score each ROI response using training-pool mean and SD.",
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path.home() / "projects/revision/data/nsd_preprocessed/nsddata",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path.home() / "projects/revision/data/nsd_preprocessed/features",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path.home() / "projects/revision/code/source_code",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "projects/revision/results/nsd_individual20k",
    )
    args = parser.parse_args()
    if args.accum < 1:
        parser.error("--accum must be at least 1")
    if (args.optimizer, args.accum) != ("adam", 2) and (
        args.output_dir.resolve()
        == (Path.home() / "projects/revision/results/nsd_individual20k").resolve()
    ):
        parser.error("use a separate --output-dir for a different optimizer protocol")
    for subject in args.subjects:
        for roi in args.rois:
            train_one(
                subject,
                roi,
                args.gpu,
                args.prepared_dir,
                args.features_dir,
                args.source_dir,
                args.output_dir,
                args.standardize_target,
                args.optimizer,
                args.accum,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
