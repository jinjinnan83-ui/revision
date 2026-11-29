#!/usr/bin/env python3
"""Run the NSD scratch and finetuned small-data models from the paper methods.

Protocol:
  * scratch: ImageNet-pretrained trainable ResNet-50 backbone and randomly
    initialized linear readout;
  * finetuned: ImageNet-pretrained trainable ResNet-50 backbone and a linear
    readout initialized to the leave-one-subject-out mean of the individual-20K
    readout weights;
  * AdamW, learning rate 1e-4, batch size 32, validation every 100 iterations,
    patience 20, and at most 100 epochs.

The public ``individual_model.py`` has two inconsistencies with the paper:
it initializes the scratch backbone randomly and uses Adam rather than AdamW.
Per the user's decision, this runner follows the paper text for both settings.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
ROIS = ("V1v", "FFA1", "EBA", "PPA")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class ArrayImageDataset(Dataset):
    def __init__(self, images: np.ndarray, responses: np.ndarray):
        self.images = np.asarray(images, dtype=np.uint8)
        self.responses = np.asarray(responses, dtype=np.float32).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = torch.from_numpy(
            np.array(self.images[index], dtype=np.float32, copy=True)
        ).div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std
        target = torch.from_numpy(self.responses[index])
        return image, target


def read_h5_rows(path: Path, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    with h5py.File(path, "r") as stream:
        images = np.asarray(stream["stimuli"][unique_rows], dtype=np.uint8)
        images = images[inverse]
    if images.shape != (len(rows), 3, 227, 227):
        raise RuntimeError(f"{path}: unexpected sampled shape {images.shape}")
    return images


def source_subset(n_rows: int, train_size: int, subject: int) -> np.ndarray:
    """Match ``random.seed(subject); random.sample(range(n), train_size)``."""
    rng = random.Random(subject)
    return np.asarray(rng.sample(range(n_rows), train_size), dtype=np.int64)


def load_group_readout(
    checkpoint_root: Path, target_subject: int, roi: str, n_subjects: int = 8
) -> tuple[torch.Tensor, torch.Tensor, int]:
    weights, biases = [], []
    for subject in range(1, n_subjects + 1):
        if subject == target_subject:
            continue
        path = (
            checkpoint_root
            / f"S{subject}"
            / roi
            / f"best_resnet50_{roi}_individual_linear.pth.tar"
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint["state_dict"]
        weights.append(state["readout.linear.weight"].float())
        biases.append(state["readout.linear.bias"].float())
    if len(weights) != n_subjects - 1:
        raise RuntimeError(
            f"S{target_subject}/{roi}: expected {n_subjects - 1} readouts, "
            f"found {len(weights)}"
        )
    return torch.stack(weights).mean(0), torch.stack(biases).mean(0), len(weights)


def make_model(method: str, device: torch.device):
    from models import Encoder, FeatCore, SimpleLinear

    # Paper: scratch and finetuned both start from ImageNet ResNet-50.
    core = FeatCore(pretrained=True, finetune=True)
    readout = SimpleLinear(
        core(torch.randn(1, 3, 256, 256)).size()[1:],
        1,
    )
    return Encoder(core, readout).to(device)


def evaluate(loader, model):
    from usefuncs import compute_predictions, compute_scores

    if hasattr(loader, "generator"):
        loader.generator = None
    truth, predictions = compute_predictions(loader, model)
    return (
        float(compute_scores(truth, predictions)),
        np.asarray(predictions).reshape(-1),
        np.asarray(truth).reshape(-1),
    )


def train_model(
    method: str,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    initial_readout: tuple[torch.Tensor, torch.Tensor] | None,
    seed: int,
    max_epochs: int,
):
    from usefuncs import full_objective, masked_MSEloss

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(method, device)
    if initial_readout is not None:
        with torch.no_grad():
            model.readout.linear.weight.copy_(
                initial_readout[0].to(device)
            )
            model.readout.linear.bias.copy_(initial_readout[1].to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = masked_MSEloss
    best_corr = -1.0
    best_state = None
    best_epoch = 0
    best_iteration = 0
    patience = 20
    tracker = 0
    iteration = 0
    started = time.monotonic()
    curve = []

    optimizer.zero_grad()
    for epoch in range(max_epochs):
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

            optimizer.step()
            optimizer.zero_grad()

            if iteration % 100 == 0:
                model.eval()
                val_corr, _, _ = evaluate(val_loader, model)
                model.train()
                curve.append(
                    {
                        "epoch": epoch + 1,
                        "iteration": iteration,
                        "train_loss": float(objective.item()),
                        "val_r": float(val_corr),
                    }
                )
                if val_corr >= best_corr:
                    best_corr = float(val_corr)
                    best_epoch = epoch + 1
                    best_iteration = iteration
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    tracker = 0
                else:
                    tracker += 1
                    if tracker == patience:
                        break
        if tracker == patience:
            break

    if best_state is None:
        raise RuntimeError("Training finished without a validation checkpoint")
    model.load_state_dict(best_state)
    val_r, val_prediction, val_true = evaluate(val_loader, model)
    test_r, test_prediction, test_true = evaluate(test_loader, model)
    return (
        {
            "best_epoch": best_epoch,
            "best_iteration": best_iteration,
            "val_r": val_r,
            "test_r": test_r,
            "n_iterations": iteration,
            "seconds": time.monotonic() - started,
        },
        curve,
        test_prediction,
        test_true,
        val_prediction,
        val_true,
    )


def read_completed(path: Path) -> tuple[list[dict], set[int]]:
    if not path.exists():
        return [], set()
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    done = {
        int(row["train_size"])
        for row in rows
        if row.get("test_r") not in (None, "", "nan")
    }
    return rows, done


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", required=True)
    parser.add_argument("--rois", nargs="+", choices=ROIS, default=list(ROIS))
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("scratch", "finetuned"),
        default=["scratch", "finetuned"],
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=None,
        help="Override the Python random seed used for training-row sampling.",
    )
    parser.add_argument(
        "--standardize-target",
        action="store_true",
        help="Z-score each ROI response using the training-pool mean and SD.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save final validation and test predictions as .npy files.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--nsd-root", type=Path, default=Path("/nfs/z1/zhenlab/NSD")
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "data"
        / "nsd_preprocessed"
        / "nsddata",
    )
    parser.add_argument(
        "--individual-checkpoint-root",
        type=Path,
        default=Path.home()
        / "projects"
        / "revision"
        / "results"
        / "nsd_individual20k"
        / "checkpoints",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects" / "revision",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path.home() / "projects" / "revision" / "results" / "nsd_small_data",
    )
    args = parser.parse_args()

    project = args.project_root
    prepared = args.prepared_dir
    source = project / "code" / "source_code"
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(Path(__file__).parent))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    torch.backends.cudnn.benchmark = True

    for subject in args.subjects:
        split = np.load(prepared / f"S{subject}_splits.npz")
        train_rows = split["train_feature_rows"].astype(np.int64)
        train_trials = split["train_trials"].astype(np.int64)
        val_rows = split["val_feature_rows"].astype(np.int64)
        test_rows = split["test_feature_rows"].astype(np.int64)
        responses_all = np.load(
            prepared / f"S{subject}_responses_all_trials.npy",
            allow_pickle=True,
        ).tolist()
        val_responses = np.load(
            prepared / f"S{subject}_val_responses.npy",
            allow_pickle=True,
        ).tolist()
        test_responses = np.load(
            prepared / f"S{subject}_test_responses.npy",
            allow_pickle=True,
        ).tolist()

        stimulus_path = (
            args.nsd_root
            / "nsddata_stimuli"
            / "stimuli"
            / "nsd"
            / f"S{subject}_stimuli_227.h5py"
        )
        val_images = read_h5_rows(stimulus_path, val_rows)
        test_images = read_h5_rows(stimulus_path, test_rows)

        train_responses = {}
        val_loaders = {}
        test_loaders = {}
        readouts = {}
        tasks = {}
        for roi in args.rois:
            train_responses[roi] = np.asarray(responses_all[roi]).reshape(-1)[
                train_trials
            ]
            val_y = np.asarray(val_responses[roi]).reshape(-1)
            test_y = np.asarray(test_responses[roi]).reshape(-1)
            if args.standardize_target:
                target_mean = float(train_responses[roi].mean())
                target_std = float(train_responses[roi].std())
                if not np.isfinite(target_std) or target_std == 0:
                    raise RuntimeError(
                        f"S{subject}/{roi}: invalid target SD {target_std}"
                    )
                train_responses[roi] = (
                    train_responses[roi] - target_mean
                ) / target_std
                val_y = (val_y - target_mean) / target_std
                test_y = (test_y - target_mean) / target_std
            val_loaders[roi] = DataLoader(
                ArrayImageDataset(val_images, val_y),
                batch_size=32,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=True,
            )
            test_loaders[roi] = DataLoader(
                ArrayImageDataset(test_images, test_y),
                batch_size=32,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=True,
            )

            readout = None
            readout_count = 0
            if "finetuned" in args.methods:
                readout_w, readout_b, readout_count = load_group_readout(
                    args.individual_checkpoint_root,
                    subject,
                    roi,
                )
                readout = (readout_w, readout_b)
                if args.standardize_target:
                    readout = (
                        readout[0] / target_std,
                        (readout[1] - target_mean) / target_std,
                    )
            readouts[roi] = (readout, readout_count)

            for method in args.methods:
                method_dir = args.output_root / method
                method_dir.mkdir(parents=True, exist_ok=True)
                result_path = method_dir / f"S{subject}_{roi}.csv"
                rows, done = read_completed(result_path)
                if done:
                    log(f"S{subject} {roi} {method}: skip sizes {sorted(done)}")
                tasks[(roi, method)] = {
                    "path": result_path,
                    "rows": rows,
                    "done": done,
                }

        for train_size in args.sizes:
            if train_size > len(train_rows):
                raise RuntimeError(
                    f"S{subject}: train_size={train_size} exceeds "
                    f"pool={len(train_rows)}"
                )
            selected = source_subset(
                len(train_rows),
                train_size,
                subject if args.subset_seed is None else args.subset_seed,
            )
            train_images = read_h5_rows(stimulus_path, train_rows[selected])
            n_unique_images = int(len(np.unique(train_rows[selected])))
            log(
                f"S{subject} size={train_size}: rows={len(selected)} "
                f"unique_images={n_unique_images}"
            )

            for roi in args.rois:
                for method in args.methods:
                    task = tasks[(roi, method)]
                    if train_size in task["done"]:
                        continue
                    train_set = ArrayImageDataset(
                        train_images, train_responses[roi][selected]
                    )
                    generator = torch.Generator()
                    generator.manual_seed(
                        100000 * subject
                        + 1000 * ROIS.index(roi)
                        + train_size
                        + (37 if method == "finetuned" else 0)
                    )
                    train_loader = DataLoader(
                        train_set,
                        batch_size=32,
                        shuffle=True,
                        num_workers=args.workers,
                        pin_memory=True,
                        drop_last=False,
                        generator=generator,
                    )
                    seed = (
                        20221022
                        + subject * 10000
                        + ROIS.index(roi) * 1000
                        + train_size
                        + (17 if method == "finetuned" else 0)
                    )
                    log(
                        f"S{subject} {roi} {method} size={train_size}: "
                        f"rows={len(selected)}"
                    )
                    readout, readout_count = readouts[roi]
                    (
                        metrics,
                        curve,
                        test_prediction,
                        test_true,
                        val_prediction,
                        val_true,
                    ) = train_model(
                        method,
                        train_loader,
                        val_loaders[roi],
                        test_loaders[roi],
                        device,
                        readout if method == "finetuned" else None,
                        seed,
                        args.epochs,
                    )
                    row = {
                        "subject": subject,
                        "roi": roi,
                        "method": method,
                        "train_size": train_size,
                        "n_unique_images": n_unique_images,
                        "scratch_backbone_init": (
                            "imagenet_paper"
                            if method == "scratch"
                            else "imagenet"
                        ),
                        "readout_initialization": (
                            "random"
                            if method == "scratch"
                            else f"mean_of_{readout_count}_other_subjects"
                        ),
                        **metrics,
                    }
                    rows = [
                        existing
                        for existing in task["rows"]
                        if int(existing["train_size"]) != train_size
                    ]
                    rows.append(row)
                    rows.sort(key=lambda item: int(item["train_size"]))
                    write_rows(task["path"], rows)
                    task["rows"] = rows
                    task["done"].add(train_size)
                    curve_path = (
                        args.output_root
                        / "curves"
                        / method
                        / f"S{subject}_{roi}_size{train_size}.csv"
                    )
                    curve_path.parent.mkdir(parents=True, exist_ok=True)
                    write_rows(curve_path, curve)
                    if args.save_predictions:
                        prediction_dir = (
                            args.output_root
                            / "predictions"
                            / method
                            / f"S{subject}_{roi}"
                        )
                        prediction_dir.mkdir(parents=True, exist_ok=True)
                        np.save(
                            prediction_dir / f"size{train_size}_test_pred.npy",
                            test_prediction,
                        )
                        np.save(
                            prediction_dir / f"size{train_size}_test_true.npy",
                            test_true,
                        )
                        np.save(
                            prediction_dir / f"size{train_size}_val_pred.npy",
                            val_prediction,
                        )
                        np.save(
                            prediction_dir / f"size{train_size}_val_true.npy",
                            val_true,
                        )
                    log(
                        f"  val_r={metrics['val_r']:.4f} "
                        f"test_r={metrics['test_r']:.4f} "
                        f"best_epoch={metrics['best_epoch']} "
                        f"iters={metrics['n_iterations']} "
                        f"time={metrics['seconds']:.1f}s"
                    )
                    del train_set, train_loader
                    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
