#!/usr/bin/env python3
"""Rank ImageNet classes by predicted LAION ROI response under BigGAN samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_pretrained_biggan import one_hot_from_int, truncated_noise_sample

from linear_ensemble_predictor import FaceLinearEnsemblePredictor
from neurogen_adapter import load_biggan, prepare_encoder_input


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


def write_scores(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).sort_values("class_id").to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.home() / "projects/revision")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--roi", required=True, choices=["OFA", "FFA1", "FFA2"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-noise", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--truncation", type=float, default=0.1)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used to draw the shared set of initial BigGAN noise vectors.",
    )
    parser.add_argument("--class-start", type=int, default=0)
    parser.add_argument("--class-end", type=int, default=1000)
    parser.add_argument("--fit-path", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (
        args.project_root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
        / "class_rankings_nonholdout_norm"
        / f"{args.subject}_{args.roi}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "class_scores.csv"
    device = torch.device(args.device)
    fit_path = args.fit_path or (
        args.project_root
        / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm/fits"
        / f"{args.subject}_face_ensemble.npz"
    )
    fit_path = Path(fit_path)
    if not fit_path.is_file():
        raise FileNotFoundError(f"Missing fitted ensemble: {fit_path}")

    model_dir = args.project_root / "models/biggan-deep-256"
    config = {
        "subject": args.subject,
        "roi": args.roi,
        "fit_path": str(fit_path.resolve()),
        "fit_sha256": sha256_file(fit_path),
        "n_noise": args.n_noise,
        "truncation": args.truncation,
        "seed": args.seed,
        "class_start": args.class_start,
        "class_end": args.class_end,
        "model_config_sha256": sha256_file(model_dir / "config.json"),
        "model_weights_sha256": sha256_file(model_dir / "pytorch_model.bin"),
    }
    config_path = output_dir / "ranking_config.json"
    if args.resume:
        if not config_path.is_file() or not score_path.is_file():
            raise RuntimeError(
                f"Cannot resume {output_dir}: missing ranking_config.json "
                "or class_scores.csv"
            )
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        if previous_config != config:
            raise RuntimeError(
                f"Cannot resume {output_dir}: ranking configuration changed"
            )
        scores = pd.read_csv(score_path)
    else:
        write_json(config_path, config)
        scores = pd.DataFrame(
            columns=[
                "class_id",
                "mean_prediction",
                "sd_prediction",
                "n_noise",
            ]
        )

    completed = set(scores["class_id"].astype(int)) if len(scores) else set()
    generator = load_biggan(model_dir, device)
    predictor = FaceLinearEnsemblePredictor(
        args.project_root,
        args.subject,
        args.roi,
        device,
        fit_path=fit_path,
    ).eval()

    noise_path = output_dir / "initial_noise.npy"
    if args.resume:
        noise = np.load(noise_path)
        if noise.shape != (args.n_noise, 128):
            raise RuntimeError(
                f"{noise_path}: expected {(args.n_noise, 128)}, "
                f"found {noise.shape}"
            )
    else:
        noise = truncated_noise_sample(
            batch_size=args.n_noise,
            truncation=args.truncation,
            seed=args.seed,
        )
        np.save(noise_path, noise)
    noise = torch.tensor(noise, dtype=torch.float32, device=device)

    rows = scores.to_dict("records")
    with torch.inference_mode():
        for class_id in range(args.class_start, args.class_end):
            if class_id in completed:
                continue
            predictions = []
            for start in range(0, args.n_noise, args.batch_size):
                z = noise[start : start + args.batch_size]
                class_vector = torch.tensor(
                    one_hot_from_int(
                        [class_id] * len(z),
                        batch_size=len(z),
                    ),
                    dtype=torch.float32,
                    device=device,
                )
                generated = generator(z, class_vector, args.truncation)
                _, encoder_input = prepare_encoder_input(generated, "imagenet")
                predictions.append(predictor(encoder_input).reshape(-1).cpu())
            values = torch.cat(predictions).numpy()
            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"{args.subject}/{args.roi}/class {class_id}: "
                    "non-finite predicted responses"
                )
            rows.append(
                {
                    "class_id": class_id,
                    "mean_prediction": float(values.mean()),
                    "sd_prediction": float(values.std(ddof=1)),
                    "n_noise": args.n_noise,
                }
            )
            if class_id % 10 == 0:
                write_scores(score_path, rows)
                log(
                    f"{args.subject}/{args.roi}: class={class_id} "
                    f"mean={values.mean():.4f}"
                )

    frame = pd.DataFrame(rows).sort_values("class_id")
    write_scores(score_path, rows)
    expected_classes = set(range(args.class_start, args.class_end))
    completed_classes = set(frame["class_id"].astype(int))
    if completed_classes == expected_classes and args.class_start == 0 and args.class_end == 1000:
        top = frame.nlargest(10, "mean_prediction")
        names = json.loads(
            (model_dir / "imagenet_classes.json").read_text(encoding="utf-8")
        )
        top["class_name"] = [names[int(class_id)] for class_id in top["class_id"]]
        if len(top) != 10 or top["class_id"].nunique() != 10:
            raise RuntimeError("Top-10 class selection is incomplete or non-unique")
        top.to_csv(output_dir / "top10_classes.csv", index=False)
        write_json(
            output_dir / "ranking_metadata.json",
            {
                **config,
                "device": str(device),
                "n_classes_scored": len(frame),
                "top10_mean_prediction_min": float(top["mean_prediction"].min()),
                "top10_mean_prediction_max": float(top["mean_prediction"].max()),
            },
        )
        print(
            top[
                ["class_id", "class_name", "mean_prediction"]
            ].to_string(index=False)
        )
    else:
        log(
            "Partial class range completed; top10_classes.csv was not written "
            "because the full 1,000-class search is required."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
