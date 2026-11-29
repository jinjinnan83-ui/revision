"""用训练好的 individual-20K 模型给所有刺激图生成预测，供 ensemble 使用。

ensemble 的输入是"其他被试的 individual-20K 模型对同一张图的预测"，
所以先要把每个 (被试, ROI) 的模型在全部 25,052 张图上跑一遍前向，
存成一个 (25052,) 的数组，后面按图像下标直接索引。

用法（服务器上）：
    ~/pytorch/bin/python gen_individual_predictions.py \
        --ckpt_dir ~/projects/revision/results/laion_voxelz_v1/main/individual20k \
        --out_dir  ~/projects/revision/results/laion_voxelz_v1/main/individual20k/preds

输出：
    <out_dir>/pred_<subject>_<roi>.npy   (25052,) float32
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import analysis_units, provenance_v2  # noqa: E402
from training_utils import (
    atomic_write_json,
    load_json,
    sha256_file,
)  # noqa: E402

DATA = Path.home() / "projects" / "revision" / "data" / "laion"
LAION_ROOT = Path(
    os.environ.get("LAION_ROOT", "/nfs/z1/zhenlab/LAION-fMRI")
)
SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["V1v", "FFA1", "EBA", "PPA"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_stimuli_order(n_images: int) -> str:
    """The image cache order must equal the metadata row order."""
    order_path = DATA / "stimuli_227_order.json"
    if not order_path.is_file():
        raise SystemExit(
            f"missing {order_path}; rebuild the stimuli cache with "
            "prep_stimuli_227.py so the order manifest exists"
        )
    order = json.loads(order_path.read_text(encoding="utf-8"))
    with (LAION_ROOT / "stimuli" / "task-images_metadata.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        names = [str(row["image_name"]) for row in csv.DictReader(handle)]
    expected = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    if order.get("sha256") != expected:
        raise SystemExit("stimuli cache order differs from the metadata table")
    if len(names) != n_images or int(order.get("n", -1)) != n_images:
        raise SystemExit("stimuli cache row count differs from the metadata table")
    return str(order_path)


def load_analysis_status(path: Path) -> dict[tuple[str, str], dict]:
    rows = analysis_units.read_path(path)
    return {
        (row["subject"], row["target_key"]): row
        for row in rows
    }


def load_run_manifest(path: Path | None, analysis_path: Path | None):
    if path is not None:
        manifest_path = path
    else:
        base = analysis_path
        if base is not None and base.is_file():
            base = base.parent
        if base is None:
            raise ValueError(
                "individual prediction generation requires --run-manifest "
                "or --analysis-units"
            )
        manifest_path = base.parent / "run_manifest.json"
    return provenance_v2.validate_manifest(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )


class AllStim(Dataset):
    def __init__(self, stim: np.ndarray):
        self.stim = stim

    def __len__(self) -> int:
        return len(self.stim)

    def __getitem__(self, i: int):
        arr = np.array(self.stim[i], dtype=np.float32, copy=True)
        x = torch.from_numpy(arr).div_(255.0)
        return (x - MEAN) / STD, i


def build_model() -> nn.Module:
    backbone = resnet50(weights=None)          # 权重全部从 checkpoint 读入
    core = nn.Sequential(*list(backbone.children())[:-2])
    return nn.Sequential(core, nn.AdaptiveMaxPool2d(1), nn.Flatten(1), nn.Linear(2048, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS)
    ap.add_argument("--rois", nargs="+", choices=ROIS, default=ROIS)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--analysis-units", type=Path, default=None)
    ap.add_argument("--run-manifest", type=Path, default=None)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--wait-seconds", type=int, default=60)
    ap.add_argument("--wait-timeout", type=int, default=0)
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute predictions even if a cache file exists.",
    )
    args = ap.parse_args()

    ckpt_dir, out_dir = Path(args.ckpt_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    stim = np.load(DATA / "stimuli_227.npy", mmap_mode="r")
    order_manifest = verify_stimuli_order(len(stim))
    stimuli_sha256 = sha256_file(DATA / "stimuli_227.npy")
    statuses = (
        load_analysis_status(args.analysis_units)
        if args.analysis_units is not None
        else {}
    )
    run_manifest = load_run_manifest(
        args.run_manifest,
        args.analysis_units,
    )
    expected_stimuli_sha256 = run_manifest.get("assets", {}).get("stimuli_227")
    if not expected_stimuli_sha256 or stimuli_sha256 != expected_stimuli_sha256:
        raise RuntimeError(
            "current stimuli cache hash differs from the run manifest"
        )
    eligible_cells = []
    if statuses:
        for subj in args.subjects:
            for roi in args.rois:
                row = statuses.get((subj, f"main:{roi}"))
                if row is None:
                    raise RuntimeError(f"analysis_units missing main:{roi} for {subj}")
                if row["analysis_status"] == "eligible":
                    eligible_cells.append((subj, roi))
    else:
        eligible_cells = [(subj, roi) for subj in args.subjects for roi in args.rois]
    if args.wait:
        deadline = time.time() + args.wait_timeout if args.wait_timeout > 0 else None
        while True:
            missing = [
                (subj, roi)
                for subj, roi in eligible_cells
                if not (ckpt_dir / f"ckpt_{subj}_{roi}_imagenet.pt").is_file()
            ]
            if not missing:
                break
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for eligible checkpoints: {missing}"
                )
            log(
                f"waiting for {len(missing)} eligible checkpoints; "
                f"next check in {args.wait_seconds}s"
            )
            time.sleep(args.wait_seconds)
    eligible_set = set(eligible_cells)
    loader = DataLoader(AllStim(stim), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    for subj in args.subjects:
        for roi in args.rois:
            ckpt_path = ckpt_dir / f"ckpt_{subj}_{roi}_imagenet.pt"
            out_path = out_dir / f"pred_{subj}_{roi}.npy"
            if statuses and (subj, roi) not in eligible_set:
                log(f"skip {subj}/{roi}: non-eligible analysis_units cell")
                continue
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            checkpoint_sha256 = sha256_file(ckpt_path)
            metadata_path = out_dir / f"pred_{subj}_{roi}.json"
            if out_path.exists() and metadata_path.exists() and not args.overwrite:
                metadata = load_json(metadata_path)
                cache_valid = (
                    metadata.get("checkpoint_sha256") == checkpoint_sha256
                    and metadata.get("prediction_sha256") == sha256_file(out_path)
                    and metadata.get("n_images") == len(stim)
                )
                if cache_valid:
                    cached = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    cached_payload = cached.get("provenance", {})
                    provenance_v2.validate_provenance_v2(cached_payload)
                    provenance_v2.validate_payload_against_manifest(
                        cached_payload, run_manifest
                    )
                    if metadata.get("manifest_sha256") != cached_payload["manifest_sha256"]:
                        raise RuntimeError(
                            f"prediction cache for {subj}/{roi} belongs to "
                            "another protocol manifest; rerun with --overwrite"
                        )
                    if cached_payload.get("stimuli_sha256") != stimuli_sha256:
                        raise RuntimeError(
                            f"prediction cache for {subj}/{roi} was generated "
                            "from a different stimuli cache"
                        )
                    if metadata.get("stimuli_order_sha256") != sha256_file(
                        Path(order_manifest)
                    ):
                        raise RuntimeError(
                            f"prediction cache for {subj}/{roi} has a stale order manifest"
                        )
                    del cached
                    log(f"跳过 {subj} {roi}（缓存与当前 checkpoint 匹配）")
                    continue
                raise RuntimeError(
                    f"Stale prediction cache for {subj}/{roi}. "
                    "Rerun with --overwrite."
                )
            if out_path.exists() and metadata_path.exists() and args.overwrite:
                log(f"覆盖 {subj} {roi} 的预测缓存")

            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            payload = checkpoint.get("provenance", {})
            provenance_v2.validate_provenance_v2(payload)
            provenance_v2.validate_payload_against_manifest(payload, run_manifest)
            if payload.get("stimuli_sha256") != stimuli_sha256:
                raise RuntimeError(
                    f"{ckpt_path}: checkpoint stimuli hash differs from current cache"
                )
            model = build_model().to(device)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            preds = np.zeros(len(stim), dtype=np.float32)
            t0 = time.time()
            with torch.no_grad():
                for x, idx in loader:
                    out = model(x.to(device, non_blocking=True)).squeeze(1)
                    preds[idx.numpy()] = out.cpu().numpy()
            if not np.isfinite(preds).all():
                raise RuntimeError(f"Non-finite predictions for {subj}/{roi}")
            temporary = out_path.with_name(out_path.name + ".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, preds)
            temporary.replace(out_path)
            atomic_write_json(
                metadata_path,
                {
                    "subject": subj,
                    "roi": roi,
                    "checkpoint_path": str(ckpt_path.resolve()),
                    "checkpoint_sha256": checkpoint_sha256,
                    "prediction_path": str(out_path.resolve()),
                    "prediction_sha256": sha256_file(out_path),
                    "n_images": int(len(preds)),
                    "stimuli_path": str((DATA / "stimuli_227.npy").resolve()),
                    "stimuli_shape": list(stim.shape),
                    "stimuli_order_manifest": order_manifest,
                    "stimuli_order_sha256": sha256_file(
                        Path(order_manifest)
                    ),
                    "stimuli_sha256": stimuli_sha256,
                    "manifest_sha256": payload["manifest_sha256"],
                    "protocol_id": payload["protocol_id"],
                    "response_sha256": payload["response_sha256"],
                },
            )
            log(f"{subj} {roi}: {len(preds)} 张图, 均值 {preds.mean():.4f}, "
                f"用时 {time.time() - t0:.0f}s")
            del model
            torch.cuda.empty_cache()
    log("完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
