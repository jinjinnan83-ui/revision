"""scratch 编码模型：从零训练 ResNet-50 + linear readout（论文的第二个模型）。

论文规定（Gu et al. 2022, Methods）
----------------------------------
  "scratch model, which shares the same architecture as the individual-20K model
   but is trained on only a subset of the available training data, i.e. 10 to 800
   image-brain response pairs"
  "We initialized the feature extractor with ImageNet pretrained weights for the
   individual-20K, scratch and finetuned models. The linear readout was randomly
   initialized for the individual-20K and the scratch models."
  "the parameters in both the feature extractor and readout were updated"
  "The optimizer was AdamW and batch size was set to 32."
  "trained until the correlation ... in the validation set stopped increasing"

注意：作者原码 `individual_model.py` 里 scratch 走的是 `pretrained=False`（主干也随机
初始化），与论文正文矛盾。本脚本用 `--init` 把两种都做成可选项，默认 `imagenet`
（跟论文正文）。

数据划分（与 §3.1 一致）
----------------------
  训练集：被试独有图，**每次呈现一行**（不平均）
  验证集：从独有图里按论文挑 500 张做早停，目标 = 随机 2 次呈现的平均
  测试集：1,492 张共享图，随机 2 次呈现平均（与 Ridge 模型共用同一套抽签）

训练规模（论文 Fig. 2 的 x 轴，从图上量出来是 10 档）
----------------------------------------------------
  10, 50, 100, 200, 300, 400, 500, 600, 700, 800

用法（服务器上，一次跑一个 被试 x ROI x 初始化）：
    ~/pytorch/bin/python exp_scratch_model.py \
        --subject sub-01 --roi V1v --init imagenet --gpu 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import provenance_v2  # noqa: E402
from training_utils import (  # noqa: E402
    atomic_write_json,
    combine_digests,
    run_manifest_path_for_responses,
    sha256_array,
    sha256_file,
    sha256_names,
    validate_stimuli_assets,
)

LAION_ROOT = Path("/nfs/z1/zhenlab/LAION-fMRI")
DATA = Path.home() / "projects" / "revision" / "data" / "laion"
OUT = Path.home() / "projects" / "revision" / "results" / "scratch_model"

ROIS = ["V1v", "FFA1", "EBA", "PPA"]
SIZES = [10, 50, 100, 200, 300, 400, 500, 600, 700, 800]
SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class StimDataset(Dataset):
    """按 (图像下标, 目标) 取数据；图像来自 227x227 uint8 缓存。"""

    def __init__(self, stim: np.ndarray, rows: np.ndarray, y: np.ndarray):
        self.stim = stim
        self.rows = rows.astype(np.int64)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        # memmap 是只读的，先拷成可写数组再转 tensor
        arr = np.array(self.stim[self.rows[i]], dtype=np.float32, copy=True)
        x = torch.from_numpy(arr).div_(255.0)
        x = (x - MEAN) / STD
        return x, torch.tensor([self.y[i]], dtype=torch.float32)


def build_data(
    subject: str,
    roi: str,
    n_val: int = 500,
    seed: int = 0,
    response_dir: str | Path | None = None,
):
    """返回训练行、验证集、测试集（全部按 §3.1 的口径）。"""
    response_root = (
        Path(response_dir)
        if response_dir is not None
        else DATA / "roi_responses"
    )
    d = np.load(response_root / f"{subject}.npz", allow_pickle=True)
    labels = d["image_label"]
    resp = d["responses"].astype(np.float64)
    rois = list(d["roi_names"])
    j = rois.index(roi)
    y_roi = resp[:, j]

    uniq, inv = np.unique(labels, return_inverse=True)
    trials_of = {i: np.flatnonzero(inv == i) for i in range(len(uniq))}
    cnt = np.array([len(trials_of[i]) for i in range(len(uniq))])

    meta = pd.read_csv(LAION_ROOT / "stimuli" / "task-images_metadata.csv")
    shared = set(meta.loc[meta["unique_or_shared"] == "shared", "image_name"])
    is_shared = np.array([u in shared for u in uniq])
    is_shared_trial = np.array([u in shared for u in labels])
    # uniq 是字典序排好的，而 stimuli 缓存是按元数据行顺序 —— 需要一次名字映射
    pos = {n: i for i, n in enumerate(meta["image_name"].astype(str))}
    stim_of_uniq = np.array([pos[u] for u in uniq], dtype=np.int64)

    # ---- 验证集：论文做法，从独有图里挑 500 张，平均 2 次呈现 ----
    rng_val = np.random.default_rng(1000 + seed)
    own_imgs = np.flatnonzero(~is_shared)
    val_imgs = rng_val.choice(own_imgs, size=min(n_val, len(own_imgs)), replace=False)
    val_rows = np.array([rng_val.choice(trials_of[i], size=2, replace=False)
                         for i in val_imgs])
    val_y = y_roi[val_rows].mean(axis=1)

    # ---- 训练集：剩下的独有图，每次呈现一行 ----
    train_img_mask = np.zeros(len(uniq), dtype=bool)
    train_img_mask[own_imgs] = True
    train_img_mask[val_imgs] = False
    train_rows = np.flatnonzero(~is_shared_trial & train_img_mask[inv])
    train_y = y_roi[train_rows]

    # ---- 测试集：与 exp_individual_model.py 完全相同的抽签（seed=0）----
    test_idx = np.flatnonzero(is_shared & (cnt >= 2))
    rng_test = np.random.default_rng(0)
    test_rows = np.array([rng_test.choice(trials_of[i], size=2, replace=False)
                          for i in test_idx])
    test_y = y_roi[test_rows].mean(axis=1)

    # 训练行是"试次"下标；取图像时要换成对应图像在 stimuli 缓存里的下标
    info = dict(n_train_rows=len(train_rows), n_val=len(val_imgs), n_test=len(test_idx))
    fingerprints = {
        "train_rows_sha256": sha256_array(train_rows),
        "val_images_sha256": sha256_names(uniq[inv[val_rows[:, 0]]]),
        "val_trial_rows_sha256": sha256_array(val_rows),
        "test_images_sha256": sha256_names(uniq[inv[test_rows[:, 0]]]),
        "test_trial_rows_sha256": sha256_array(test_rows),
    }
    split_sha256 = combine_digests(fingerprints)
    response_path = response_root / f"{subject}.npz"

    # ---- provenance v2: the response manifest is the source of truth ------
    manifest_path = response_root.parent / "manifests" / f"{subject}.json"
    if not manifest_path.is_file():
        raise SystemExit(
            f"missing response manifest {manifest_path}; training requires "
            "provenance-v2 responses (never train on old-format targets)"
        )
    response_record = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_key = f"main:{roi}"
    if target_key not in response_record.get("support_sha256", {}):
        raise SystemExit(f"{manifest_path}: no support entry for {target_key}")
    payload = dict(response_record["provenance"])
    payload.update(
        {
            "response_sha256": response_record["response_sha256"],
            "split_sha256": response_record["split_fingerprints"]["split_sha256"],
            "test_sampling_sha256": response_record["split_fingerprints"]["test_sampling_sha256"],
            "support_file_sha256": response_record["support_sha256"][target_key],
            "support_bundle_sha256": response_record["support_bundle_sha256"],
        }
    )
    provenance_v2.validate_provenance_v2(payload)
    run_manifest_path = run_manifest_path_for_responses(response_root)
    if not run_manifest_path.is_file():
        raise SystemExit(f"missing run manifest {run_manifest_path}")
    run_manifest = provenance_v2.validate_manifest(
        json.loads(run_manifest_path.read_text(encoding="utf-8"))
    )
    provenance_v2.validate_payload_against_manifest(payload, run_manifest)
    stimuli_assets = validate_stimuli_assets(
        DATA / "stimuli_227.npy",
        LAION_ROOT / "stimuli" / "task-images_metadata.csv",
        DATA / "stimuli_227_order.json",
        run_manifest,
    )
    if split_sha256 != payload["split_sha256"]:
        raise SystemExit(
            "split fingerprint differs from the frozen response manifest; "
            "refusing to train on a mismatched split"
        )
    if sha256_file(response_path) != payload["response_sha256"]:
        raise SystemExit("response file hash differs from the frozen manifest")
    return dict(
        train_trials=train_rows,
        train_img=stim_of_uniq[inv[train_rows]],
        train_y=train_y,
        val_img=stim_of_uniq[inv[val_rows[:, 0]]],
        val_y=val_y,
        test_img=stim_of_uniq[inv[test_rows[:, 0]]],
        test_y=test_y,
        info=info,
        fingerprints=fingerprints,
        split_sha256=split_sha256,
        test_sampling_sha256=combine_digests(
            {
                "test_images_sha256": fingerprints["test_images_sha256"],
                "test_trial_rows_sha256": fingerprints["test_trial_rows_sha256"],
            }
        ),
        response_path=response_path,
        response_sha256=payload["response_sha256"],
        target_key=target_key,
        provenance=payload,
        manifest_record=response_record,
        run_manifest=run_manifest,
        stimuli_assets=stimuli_assets,
    )


def make_model(init: str, device: str) -> nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V1 if init == "imagenet" else None
    backbone = resnet50(weights=weights)
    core = nn.Sequential(*list(backbone.children())[:-2])       # 去掉 avgpool + fc
    model = nn.Sequential(core, nn.AdaptiveMaxPool2d(1), nn.Flatten(1),
                          nn.Linear(2048, 1))
    return model.to(device)


def init_readout_from_others(model: nn.Module, subject: str, roi: str,
                             ckpt_dir: Path) -> tuple[int, float]:
    """finetuned 模型的做法：readout 用其他被试 individual-20K readout 的均值初始化。

    论文原文："for the 8th NSD subject's finetuned model it was initialized with the
    average weights from the individual-20K models across the remaining 7 NSD subjects"
    我们是 5 名被试，所以用其余 4 人的平均（leave-one-out）。

    返回 (来源被试数, 初始 readout 权重的标准差)，便于记录。
    """
    ws, bs = [], []
    for s in SUBJECTS:
        if s == subject:
            continue
        p = ckpt_dir / f"ckpt_{s}_{roi}_imagenet.pt"
        if not p.exists():
            raise SystemExit(f"缺少 checkpoint: {p}")
        sd = torch.load(p, map_location="cpu")["state_dict"]
        ws.append(sd["3.weight"].clone())
        bs.append(sd["3.bias"].clone())
    W = torch.stack(ws).mean(0)
    B = torch.stack(bs).mean(0)
    sd = model.state_dict()
    sd["3.weight"].copy_(W)
    sd["3.bias"].copy_(B)
    return len(ws), float(W.std())


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(device, non_blocking=True)).cpu().numpy().ravel())
        trues.append(y.numpy().ravel())
    p, t = np.concatenate(preds), np.concatenate(trues)
    return float(pearsonr(p, t)[0]), p, t


def train_one(
    model,
    train_loader,
    val_loader,
    device,
    args,
    tag: str,
    monitor_loader=None,
    on_validation=None,
    tensorboard_writer=None,
):
    """按作者循环训练：每 100 个 iteration 查一次验证集，patience 20。

    monitor_loader 只用于记录训练曲线（固定子集），不影响早停判据；
    早停只看验证集。
    """
    opt = (torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam)(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    crit = nn.MSELoss()
    best_val, best_state, best_epoch = -2.0, None, 0
    tracker, iteration, curve = 0, 0, []
    running_loss, running_loss_count = 0.0, 0

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            loss = crit(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
            running_loss += float(loss.detach())
            running_loss_count += 1
            loss.backward()
            iteration += 1
            if iteration % args.accum == 0:
                opt.step()
                opt.zero_grad()
            if iteration % 100 == 0:
                tr_r, _, _ = evaluate(model, monitor_loader or train_loader, device)
                va_r, _, _ = evaluate(model, val_loader, device)
                # 关键：evaluate() 会把模型切到 eval 模式，必须切回 train，
                # 否则 BatchNorm 的 running stats 停止更新、统计口径在 epoch 间来回跳
                model.train()
                is_best = va_r >= best_val
                if is_best:
                    best_val, best_epoch = va_r, epoch + 1
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    tracker = 0
                else:
                    tracker += 1
                record = dict(
                    iter=iteration,
                    epoch=epoch + 1,
                    train_r=tr_r,
                    val_r=va_r,
                )
                curve.append(record)
                mean_loss = running_loss / max(running_loss_count, 1)
                log(
                    f"    {tag} iter {iteration:6d} epoch {epoch + 1:3d} "
                    f"loss {mean_loss:.6f} train_r {tr_r:.4f} "
                    f"val_r {va_r:.4f} best {best_val:.4f} "
                    f"patience {tracker}/{args.patience}"
                )
                if tensorboard_writer is not None:
                    tensorboard_writer.add_scalar(
                        f"{tag}/train_mse",
                        mean_loss,
                        iteration,
                    )
                    tensorboard_writer.add_scalar(
                        f"{tag}/train_r",
                        tr_r,
                        iteration,
                    )
                    tensorboard_writer.add_scalar(
                        f"{tag}/val_r",
                        va_r,
                        iteration,
                    )
                    tensorboard_writer.add_scalar(
                        f"{tag}/best_val_r",
                        best_val,
                        iteration,
                    )
                    tensorboard_writer.add_scalar(
                        f"{tag}/patience",
                        tracker,
                        iteration,
                    )
                    tensorboard_writer.flush()
                if on_validation is not None:
                    on_validation(record, tracker, is_best)
                running_loss, running_loss_count = 0.0, 0
                if tracker >= args.patience:
                    log(f"    {tag} 早停于 iter {iteration}")
                    break
        if tracker >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val, best_epoch, iteration, curve


def main() -> int:
    ap = argparse.ArgumentParser(description="scratch 编码模型（端到端）")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--roi", required=True, choices=ROIS)
    ap.add_argument("--init", default="imagenet", choices=["imagenet", "random"])
    ap.add_argument("--train_sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"])
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--subset_seed",
        type=int,
        default=None,
        help="Override the nested training-subset seed; defaults to seed + 7.",
    )
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable cuDNN autotuning and request deterministic PyTorch algorithms.",
    )
    ap.add_argument("--save_ckpt", action="store_true",
                    help="保存最佳模型的权重（ensemble 需要）")
    ap.add_argument("--readout_init", default="random", choices=["random", "others"],
                    help="others = 用其他被试 individual-20K 的 readout 均值初始化"
                         "（论文的 finetuned 模型）；random = scratch")
    ap.add_argument("--readout_ckpt_dir", default=None,
                    help="readout_init=others 时，individual-20K checkpoint 所在目录")
    ap.add_argument(
        "--response_dir",
        default=None,
        help="Optional directory containing participant-level response NPZ files.",
    )
    ap.add_argument(
        "--tensorboard_dir",
        default=None,
        help="Optional TensorBoard root. Scalars are written every 100 iterations.",
    )
    ap.add_argument("--out_dir", default=str(OUT))
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_device(args.gpu) if torch.cuda.is_available() else None
    torch.backends.cudnn.benchmark = True
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Adaptive max pooling has no deterministic CUDA backward kernel.
        torch.use_deterministic_algorithms(True, warn_only=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # "full"（或 0）表示跑满整个训练池 —— 这就是 individual-20K 对应的条件
    sizes = [-1 if s.strip().lower() in ("full", "0") else int(s)
             for s in args.train_sizes.split(",")]
    stim = np.load(DATA / "stimuli_227.npy", mmap_mode="r")
    d = build_data(
        args.subject,
        args.roi,
        args.n_val,
        args.seed,
        response_dir=args.response_dir,
    )
    validated_assets = d["stimuli_assets"]
    log(
        f"assets verified: {validated_assets['n_images']} images, "
        f"manifest={d['run_manifest']['manifest_sha256'][:12]}"
    )
    train_rows, train_y = d["train_img"], d["train_y"]
    val_rows, val_y = d["val_img"], d["val_y"]
    test_rows, test_y = d["test_img"], d["test_y"]
    info = d["info"]
    log(f"{args.subject} {args.roi} init={args.init} | 训练池 {info['n_train_rows']} 行 "
        f"验证 {info['n_val']} 测试 {info['n_test']} | 设备 {device}")

    # 嵌套子集：固定一次随机排列，size=k 就取前 k 个
    subset_seed = args.seed + 7 if args.subset_seed is None else args.subset_seed
    perm = np.random.default_rng(subset_seed).permutation(len(train_rows))
    # 训练曲线的监控子集（固定 2000 行），避免每次检查都在全量训练集上跑前向
    n_mon = min(2000, len(train_rows))
    mon_rows = train_rows[perm[:n_mon]]
    mon_y = train_y[perm[:n_mon]]
    monitor_loader = DataLoader(StimDataset(stim, mon_rows, mon_y), batch_size=128,
                                shuffle=False, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(StimDataset(stim, val_rows, val_y), batch_size=128,
                            shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(StimDataset(stim, test_rows, test_y), batch_size=128,
                             shuffle=False, num_workers=args.workers, pin_memory=True)

    res_path = out_dir / f"res_{args.subject}_{args.roi}_{args.init}.csv"
    cur_path = out_dir / f"curve_{args.subject}_{args.roi}_{args.init}.csv"
    live_cur_path = out_dir / f"curve_live_{args.subject}_{args.roi}_{args.init}.csv"
    provenance = dict(d["provenance"])
    provenance.update(
        {
            "subject": args.subject,
            "roi": args.roi,
            "target_key": d["target_key"],
            "init": args.init,
            "seed": args.seed,
            "subset_seed": subset_seed,
            "n_val": args.n_val,
            "train_pool_rows": int(info["n_train_rows"]),
            "response_path": str(d["response_path"]),
        }
    )
    provenance_v2.validate_provenance_v2(provenance)
    atomic_write_json(
        out_dir / f"provenance_{args.subject}_{args.roi}_{args.init}.json",
        provenance,
    )
    rows, curves = [], []
    tensorboard_writer = None
    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_writer = SummaryWriter(
            log_dir=Path(args.tensorboard_dir)
            / args.subject
            / args.roi
            / args.init
        )
        log(f"TensorBoard: {Path(args.tensorboard_dir)}")

    for size in sizes:
        if size < 0:
            size = len(train_rows)
        if size > len(train_rows):
            log(f"  跳过 size={size}（训练池只有 {len(train_rows)} 行）")
            continue
        sel = perm[:size]
        tr_loader = DataLoader(StimDataset(stim, train_rows[sel], train_y[sel]),
                               batch_size=args.batch_size, shuffle=True,
                               num_workers=args.workers, pin_memory=True, drop_last=False)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = make_model(args.init, device)
        if args.readout_init == "others":
            n_src, w_std = init_readout_from_others(
                model, args.subject, args.roi, Path(args.readout_ckpt_dir))
            if size == sizes[0]:
                log(f"  readout 由 {n_src} 名其他被试的均值初始化（std={w_std:.4f}）")
        pd.DataFrame(
            columns=[
                "subject",
                "roi",
                "init",
                "train_size",
                "iter",
                "epoch",
                "train_r",
                "val_r",
            ]
        ).to_csv(live_cur_path, index=False)

        def record_curve(record, tracker, is_best):
            del tracker, is_best
            curves.append(
                dict(
                    subject=args.subject,
                    roi=args.roi,
                    init=args.init,
                    train_size=size,
                    **record,
                )
            )
            temporary = live_cur_path.with_suffix(".csv.tmp")
            pd.DataFrame(curves).to_csv(temporary, index=False)
            temporary.replace(live_cur_path)

        t0 = time.time()
        best_val, best_epoch, iters, curve = train_one(
            model, tr_loader, val_loader, device, args, f"{args.roi}/{size}",
            monitor_loader=monitor_loader,
            on_validation=record_curve,
            tensorboard_writer=tensorboard_writer)
        test_r, _, _ = evaluate(model, test_loader, device)
        tr_r_final, _, _ = evaluate(model, tr_loader, device)
        el = time.time() - t0
        rows.append(dict(subject=args.subject, roi=args.roi, init=args.init,
                         train_size=size, seed=args.seed,
                         subset_seed=subset_seed,
                         n_iters=iters, best_epoch=best_epoch,
                         best_val_r=best_val, train_r=tr_r_final, test_r=test_r,
                         response_sha256=d["provenance"]["response_sha256"],
                         split_sha256=d["provenance"]["split_sha256"],
                         test_sampling_sha256=d["provenance"]["test_sampling_sha256"],
                         support_file_sha256=d["provenance"]["support_file_sha256"],
                         support_bundle_sha256=d["provenance"]["support_bundle_sha256"],
                         manifest_sha256=d["provenance"]["manifest_sha256"],
                         provenance_version=d["provenance"]["provenance_version"],
                         pipeline_version=d["provenance"]["pipeline_version"],
                         protocol_id=d["provenance"]["protocol_id"],
                         prep_code_sha256=d["provenance"]["prep_code_sha256"],
                         train_code_sha256=d["provenance"]["train_code_sha256"],
                         train_orchestration_sha256=d["provenance"]["train_orchestration_sha256"],
                         gate_code_sha256=d["provenance"]["gate_code_sha256"],
                         seconds=round(el, 1)))
        if args.save_ckpt:
            checkpoint_path = (
                out_dir / f"ckpt_{args.subject}_{args.roi}_{args.init}.pt"
            )
            checkpoint_temporary = checkpoint_path.with_name(
                checkpoint_path.name + ".tmp"
            )
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "subject": args.subject,
                    "roi": args.roi,
                    "init": args.init,
                    "train_size": size,
                    "seed": args.seed,
                    "subset_seed": subset_seed,
                    "provenance": d["provenance"],
                    "response_sha256": d["provenance"]["response_sha256"],
                    "split_sha256": d["provenance"]["split_sha256"],
                    "manifest_sha256": d["provenance"]["manifest_sha256"],
                },
                checkpoint_temporary,
            )
            checkpoint_temporary.replace(checkpoint_path)
        log(f"  size={size:4d} | best epoch {best_epoch:3d} | "
            f"train r {tr_r_final:.4f} | val r {best_val:.4f} | test r {test_r:.4f} | {el:.0f}s")
        pd.DataFrame(rows).to_csv(res_path, index=False)
        pd.DataFrame(curves).to_csv(cur_path, index=False)
        del model
        torch.cuda.empty_cache()

    if tensorboard_writer is not None:
        tensorboard_writer.close()
    log(f"完成 -> {res_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
