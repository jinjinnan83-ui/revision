#!/usr/bin/env python3
"""Generate the optimized top-10 BigGAN images for one LAION subject/ROI."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch

from linear_ensemble_predictor import FaceLinearEnsemblePredictor
from neurogen_adapter import load_biggan, optimize_classes, save_run


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.home() / "projects/revision")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--roi", required=True, choices=["OFA", "FFA1", "FFA2"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--truncation", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--class-batch-size",
        type=int,
        default=1,
        help=(
            "Number of classes optimized together. Keep at 1 to match the "
            "original NeuroGen use of the same initial noise seed per class."
        ),
    )
    parser.add_argument("--fit-path", type=Path, default=None)
    parser.add_argument("--ranking-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    ranking_dir = args.ranking_dir or (
        args.project_root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
        / "class_rankings_nonholdout_norm"
        / f"{args.subject}_{args.roi}"
    )
    top10_path = ranking_dir / "top10_classes.csv"
    if not top10_path.is_file():
        raise FileNotFoundError(f"Missing top-10 ranking: {top10_path}")
    top = pd.read_csv(top10_path)
    if len(top) != 10 or top["class_id"].nunique() != 10:
        raise RuntimeError(
            f"{top10_path}: expected 10 unique classes, found {len(top)} rows"
        )
    output_dir = args.output_dir or (
        args.project_root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
        / "generated_nonholdout_norm"
        / f"{args.subject}_{args.roi}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    generator = load_biggan(
        args.project_root / "models/biggan-deep-256",
        device,
    )
    fit_path = args.fit_path or (
        args.project_root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm/fits"
        / f"{args.subject}_face_ensemble.npz"
    )
    fit_path = Path(fit_path)
    if not fit_path.is_file():
        raise FileNotFoundError(f"Missing fitted ensemble: {fit_path}")
    if args.class_batch_size != 1:
        log(
            "WARNING: class-batch-size > 1 changes the initial noise seed "
            "drawn for each class and is not the strict NeuroGen protocol."
        )

    config = {
        "subject": args.subject,
        "roi": args.roi,
        "fit_path": str(fit_path.resolve()),
        "fit_sha256": sha256_file(fit_path),
        "ranking_dir": str(ranking_dir.resolve()),
        "top10_sha256": sha256_file(top10_path),
        "steps": args.steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "truncation": args.truncation,
        "seed": args.seed,
        "class_batch_size": args.class_batch_size,
    }
    config_path = output_dir / "generation_config.json"
    if args.resume:
        if not config_path.is_file():
            raise RuntimeError(
                f"Cannot resume {output_dir}: missing generation_config.json"
            )
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        if previous_config != config:
            raise RuntimeError(
                f"Cannot resume {output_dir}: generation configuration changed"
            )
    else:
        write_json(config_path, config)

    predictor = FaceLinearEnsemblePredictor(
        args.project_root,
        args.subject,
        args.roi,
        device,
        fit_path=fit_path,
    ).eval()

    rows = []
    pending = []
    ordered = top.sort_values("mean_prediction", ascending=False).reset_index(drop=True)
    for rank, row in ordered.iterrows():
        rank = int(rank) + 1
        class_id = int(row["class_id"])
        class_name = str(row["class_name"])
        run_dir = output_dir / f"rank_{rank:02d}_class_{class_id:04d}"
        metrics_path = run_dir / "metrics.txt"
        if args.resume and metrics_path.exists():
            lines = metrics_path.read_text(encoding="utf-8").splitlines()
            metrics = dict(line.split("=", 1) for line in lines if "=" in line)
            rows.append(
                {
                    "rank": rank,
                    "class_id": class_id,
                    "class_name": class_name,
                    "predicted_score": float(metrics["best_score"]),
                    "best_step": int(metrics["best_step"]),
                    "image": str(run_dir / "best_image.png"),
                }
            )
            continue

        pending.append(
            {
                "rank": rank,
                "class_id": class_id,
                "class_name": class_name,
                "run_dir": run_dir,
            }
        )

    for start in range(0, len(pending), args.class_batch_size):
        batch = pending[start : start + args.class_batch_size]
        started = time.monotonic()
        results = optimize_classes(
            generator,
            predictor,
            [item["class_id"] for item in batch],
            steps=args.steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            truncation=args.truncation,
            seed=args.seed,
            device=device,
        )
        for item, result in zip(batch, results):
            save_run(result, item["run_dir"])
            rows.append(
                {
                    "rank": item["rank"],
                    "class_id": item["class_id"],
                    "class_name": item["class_name"],
                    "predicted_score": result.best_score,
                    "best_step": result.best_step,
                    "image": str(item["run_dir"] / "best_image.png"),
                }
            )
            log(
                f"{args.subject}/{args.roi} rank={item['rank']} "
                f"class={item['class_name']} score={result.best_score:.4f}"
            )
        pd.DataFrame(rows).to_csv(output_dir / "generation_summary.csv", index=False)
        log(
            f"batch ranks {batch[0]['rank']}-{batch[-1]['rank']} "
            f"time={time.monotonic() - started:.1f}s"
        )

    pd.DataFrame(rows).sort_values("rank").to_csv(
        output_dir / "generation_summary.csv",
        index=False,
    )
    write_json(
        output_dir / "generation_metadata.json",
        {
            **config,
            "device": str(device),
            "n_generated_images": len(rows),
            "all_images_present": all(
                Path(str(image_path)).is_file()
                for image_path in pd.DataFrame(rows)["image"]
            ),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
