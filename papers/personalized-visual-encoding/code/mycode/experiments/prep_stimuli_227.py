"""把全部刺激图预缩放成 227x227 的 uint8 缓存，供端到端训练直接索引。

为什么需要
----------
冻结特征（Ridge）那条路只需要 2048 维特征向量，可以离线算完。
但 scratch / finetuned 模型要**端到端**训练 ResNet-50，必须喂图像。
如果每次都从 1000x1000 的 JPEG 解码再缩放，一批 32 张光 I/O 就要 0.3 s，
而且 4 个 GPU 任务并发时会把 CPU 吃满。

所以先做一次预处理：全部 25,052 张图缩放到 227x227，存成
uint8 的内存映射数组（约 3.9 GB），训练时直接按索引取。

预处理与作者代码一致：PIL BILINEAR 缩放（= torchvision `Resize((227,227))`
对 PIL 输入的默认插值）→ 训练时再 ToTensor + ImageNet Normalize。

用法（服务器上）：
    ~/pytorch/bin/python prep_stimuli_227.py
    ~/pytorch/bin/python prep_stimuli_227.py --workers 16 --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LAION_ROOT = Path("/nfs/z1/zhenlab/LAION-fMRI")
IMG_DIR = LAION_ROOT / "stimuli" / "images"
METADATA = LAION_ROOT / "stimuli" / "task-images_metadata.csv"
OUT = Path.home() / "projects" / "revision" / "data" / "laion" / "stimuli_227.npy"
ORDER = OUT.parent / "stimuli_227_order.json"
SIZE = 227


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def order_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def write_order_manifest(names: list[str], out: Path = ORDER) -> Path:
    payload = {
        "n": len(names),
        "sha256": order_sha256(names),
        "image_names": names,
        "source_metadata": str(METADATA),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, out)
    return out


def check_order_manifest(names: list[str], out: Path = ORDER) -> bool:
    if not out.is_file():
        return False
    try:
        payload = json.loads(out.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        int(payload.get("n", -1)) == len(names)
        and payload.get("sha256") == order_sha256(names)
    )


def resize_one(name: str) -> np.ndarray:
    """读一张图 → BILINEAR 缩放到 227x227 → uint8 (3, 227, 227)。"""
    with Image.open(IMG_DIR / name) as im:
        im = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)          # (227, 227, 3)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))   # (3, 227, 227)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--order", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true", help="只检查已有缓存")
    args = ap.parse_args()

    out = Path(args.out)
    order_path = Path(args.order) if args.order else out.with_name("stimuli_227_order.json")
    meta = pd.read_csv(METADATA)
    names = meta["image_name"].astype(str).tolist()
    n = len(names)

    if args.check:
        if not out.exists():
            log(f"缓存不存在: {out}")
            return 1
        arr = np.load(out, mmap_mode="r")
        order_ok = check_order_manifest(names, out=order_path)
        shape_ok = tuple(arr.shape) == (n, 3, SIZE, SIZE) and arr.dtype == np.uint8
        log(
            f"缓存存在: {arr.shape} {arr.dtype}  {out.stat().st_size / 1e9:.2f} GB; "
            f"shape {'ok' if shape_ok else 'BAD'}; "
            f"order manifest {'ok' if order_ok else 'MISSING/STALE'}"
        )
        return 0 if shape_ok and order_ok else 1

    if out.exists():
        arr = np.load(out, mmap_mode="r")
        if arr.shape == (n, 3, SIZE, SIZE) and arr.dtype == np.uint8:
            if check_order_manifest(names, out=order_path):
                log(f"缓存已存在且形状正确，跳过: {arr.shape}")
                return 0
            log("缓存缺少 order manifest，强制重建以证明行序")
            del arr
            out.unlink()
        log("缓存形状不对，重新生成")

    out.parent.mkdir(parents=True, exist_ok=True)
    dst = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8,
                                    shape=(n, 3, SIZE, SIZE))
    log(f"开始：{n} 张图 → {out}  ({n * 3 * SIZE * SIZE / 1e9:.2f} GB)")

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, arr in zip(range(n), ex.map(resize_one, names, chunksize=64)):
            dst[i] = arr
            done += 1
            if done % 2500 == 0:
                el = time.time() - t0
                log(f"  {done}/{n}  ({done / el:.0f} 张/秒, 剩余约 {(n - done) / (done / el) / 60:.1f} 分钟)")
    dst.flush()
    del dst

    # 抽样自检：形状、取值范围、和直接读图是否一致
    arr = np.load(out, mmap_mode="r")
    idx = [0, n // 3, n // 2, n - 1]
    ok = all(arr[i].shape == (3, SIZE, SIZE) and arr[i].dtype == np.uint8 for i in idx)
    log(f"自检: 形状/类型 {'通过' if ok else '失败'}；"
        f"取值范围 [{arr.min()}, {arr.max()}]")
    ref = resize_one(names[0])
    log(f"自检: 第 0 张与现场重算完全一致 = {bool(np.array_equal(arr[0], ref))}")
    write_order_manifest(names, out=order_path)
    log(
        f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟；"
        f"order manifest -> {order_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
