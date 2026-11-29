"""finetuned 编码模型：组平均读出初始化 + 小数据端到端微调。

论文口径（Gu et al. 2022, Methods）
----------------------------------
  "The linear readout was randomly initialized for the individual-20K and the
   scratch models, while for the 8th NSD subject's finetuned model it was
   initialized with the average weights from the individual-20K models across
   the remaining 7 NSD subjects."

对应到 LAION-fMRI 的 5 名被试：每个目标被试的读出层用另外 4 名被试的
individual-20K checkpoint 读出权重求平均，骨干仍是 ImageNet 预训练权重，
然后在目标被试的数据上用 10-800 个 image-response pairs 端到端微调。

本脚本复用 exp_scratch_model.py 的数据划分、训练循环与评价函数，确保
finetuned 与 scratch / individual-20K 在同一口径下可比。

用法（服务器上，一次跑一个被试 x ROI）：
    ~/pytorch/bin/python exp_finetuned_model.py \
        --subject sub-01 --roi V1v --gpu 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from exp_scratch_model import (
    ROIS,
    SIZES,
    StimDataset,
    build_data,
    evaluate,
    log,
    make_model,
    train_one,
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import provenance_v2  # noqa: E402
from training_utils import atomic_write_json, combine_digests, sha256_file  # noqa: E402

SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
OUT = Path.home() / "projects" / "revision" / "results" / "finetuned_model"
READOUT_SOURCE = Path.home() / "projects" / "revision" / "results" / "individual20k"


def average_readout(
    source_dir: Path,
    target: str,
    roi: str,
    *,
    expected_manifest_sha256: str,
    expected_target_key: str,
):
    """Leave-one-out average of the other participants' readouts.

    Every source checkpoint must be provenance-v2 and must have been trained
    under the same protocol manifest and on the same target definition.
    """
    weights, biases = [], []
    sources = {}
    for subject in SUBJECTS:
        if subject == target:
            continue
        ckpt = source_dir / f"ckpt_{subject}_{roi}_imagenet.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"缺少 individual-20K checkpoint: {ckpt}")
        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
        payload = checkpoint.get("provenance", {})
        provenance_v2.validate_provenance_v2(payload)
        if payload["manifest_sha256"] != expected_manifest_sha256:
            raise RuntimeError(f"{ckpt}: source checkpoint belongs to another manifest")
        if payload.get("target_key") != expected_target_key:
            raise RuntimeError(f"{ckpt}: source checkpoint target differs")
        sources[subject] = payload["response_sha256"]
        state = checkpoint["state_dict"]
        weights.append(state["3.weight"].float())
        biases.append(state["3.bias"].float())
    if len(weights) != len(SUBJECTS) - 1:
        raise RuntimeError(f"{target}/{roi}: 只找到 {len(weights)} 个来源被试")
    return (
        torch.stack(weights).mean(dim=0),
        torch.stack(biases).mean(dim=0),
        provenance_v2.canonical_container(sources),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="finetuned 编码模型（组平均读出初始化）")
    ap.add_argument("--subject", required=True, choices=SUBJECTS)
    ap.add_argument("--roi", required=True, choices=ROIS)
    ap.add_argument("--init", default="imagenet", choices=["imagenet"])
    ap.add_argument("--train_sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--readout_source", default=str(READOUT_SOURCE))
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
                    help="保存每个训练规模的最佳权重（默认不保存）")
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
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    torch.backends.cudnn.benchmark = True
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Adaptive max pooling has no deterministic CUDA backward kernel.
        torch.use_deterministic_algorithms(True, warn_only=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = [-1 if s.strip().lower() in ("full", "0") else int(s)
             for s in args.train_sizes.split(",")]
    stim = np.load(
        Path.home() / "projects" / "revision" / "data" / "laion" / "stimuli_227.npy",
        mmap_mode="r",
    )
    d = build_data(
        args.subject,
        args.roi,
        args.n_val,
        args.seed,
        response_dir=args.response_dir,
    )
    train_rows, train_y = d["train_img"], d["train_y"]
    val_rows, val_y = d["val_img"], d["val_y"]
    test_rows, test_y = d["test_img"], d["test_y"]
    info = d["info"]

    mean_w, mean_b, readout_bundle = average_readout(
        Path(args.readout_source),
        args.subject,
        args.roi,
        expected_manifest_sha256=d["provenance"]["manifest_sha256"],
        expected_target_key=d["target_key"],
    )
    log(f"{args.subject} {args.roi} finetuned | 训练池 {info['n_train_rows']} 行 "
        f"验证 {info['n_val']} 测试 {info['n_test']} | 读出源 "
        f"{len(SUBJECTS) - 1} 名被试 | 设备 {device}")
    log(f"  组平均读出权重: {tuple(mean_w.shape)}, bias {mean_b.item():+.4f}")

    subset_seed = args.seed + 7 if args.subset_seed is None else args.subset_seed
    perm = np.random.default_rng(subset_seed).permutation(len(train_rows))
    n_mon = min(2000, len(train_rows))
    mon_rows, mon_y = train_rows[perm[:n_mon]], train_y[perm[:n_mon]]
    monitor_loader = DataLoader(
        StimDataset(stim, mon_rows, mon_y), batch_size=128, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    val_loader = DataLoader(
        StimDataset(stim, val_rows, val_y), batch_size=128, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    test_loader = DataLoader(
        StimDataset(stim, test_rows, test_y), batch_size=128, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    res_path = out_dir / f"res_{args.subject}_{args.roi}_finetuned.csv"
    cur_path = out_dir / f"curve_{args.subject}_{args.roi}_finetuned.csv"
    live_cur_path = out_dir / f"curve_live_{args.subject}_{args.roi}_finetuned.csv"
    provenance = dict(d["provenance"])
    provenance.update(
        {
            "subject": args.subject,
            "roi": args.roi,
            "target_key": d["target_key"],
            "init": "finetuned",
            "seed": args.seed,
            "subset_seed": subset_seed,
            "n_val": args.n_val,
            "train_pool_rows": int(info["n_train_rows"]),
            "response_path": str(d["response_path"]),
            "readout_source_bundle_sha256": readout_bundle,
        }
    )
    provenance_v2.validate_provenance_v2(provenance)
    atomic_write_json(
        out_dir / f"provenance_{args.subject}_{args.roi}_finetuned.json",
        provenance,
    )
    rows, curves = [], []
    if res_path.exists():
        old = pd.read_csv(res_path)
        old = old.drop_duplicates(subset=["train_size"], keep="last")
        provenance_columns = (
            "manifest_sha256",
            "response_sha256",
            "split_sha256",
            "test_sampling_sha256",
            "train_code_sha256",
            "train_orchestration_sha256",
        )
        resumable = all(column in old.columns for column in provenance_columns)
        if resumable:
            resumable = all(
                str(old.iloc[position][column]) == str(provenance.get(column))
                for position in range(len(old))
                for column in provenance_columns
            )
        if not resumable:
            log("  旧结果 provenance 不匹配，忽略旧行并重新训练")
            rows = []
            done = set()
        else:
            rows = old.to_dict("records")
            done = {
                int(row.train_size)
                for row in old.itertuples()
                if np.isfinite(float(row.test_r))
            }
        if cur_path.exists():
            curves = pd.read_csv(cur_path).to_dict("records")
        if done:
            log(f"  发现已有结果，跳过 {sorted(done)}")
    else:
        done = set()
    tensorboard_writer = None
    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_writer = SummaryWriter(
            log_dir=Path(args.tensorboard_dir)
            / args.subject
            / args.roi
            / "finetuned"
        )
        log(f"TensorBoard: {Path(args.tensorboard_dir)}")

    for size in sizes:
        if size < 0:
            size = len(train_rows)
        if size in done:
            continue
        if size > len(train_rows):
            log(f"  跳过 size={size}（训练池只有 {len(train_rows)} 行）")
            continue
        sel = perm[:size]
        curves = [
            record
            for record in curves
            if int(record["train_size"]) != size
        ]
        tr_loader = DataLoader(
            StimDataset(stim, train_rows[sel], train_y[sel]),
            batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, drop_last=False,
        )
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = make_model(args.init, device)
        with torch.no_grad():
            model[3].weight.copy_(mean_w.to(device))
            model[3].bias.copy_(mean_b.to(device))
        init_val_r, _, _ = evaluate(model, val_loader, device)
        init_test_r, _, _ = evaluate(model, test_loader, device)
        temporary = live_cur_path.with_name(live_cur_path.name + ".tmp")
        pd.DataFrame(curves).to_csv(temporary, index=False)
        temporary.replace(live_cur_path)

        def record_curve(record, tracker, is_best):
            del tracker, is_best
            curves.append(
                dict(
                    subject=args.subject,
                    roi=args.roi,
                    init="finetuned",
                    train_size=size,
                    **record,
                )
            )
            live_temporary = live_cur_path.with_name(
                live_cur_path.name + ".tmp"
            )
            pd.DataFrame(curves).to_csv(live_temporary, index=False)
            live_temporary.replace(live_cur_path)

        t0 = time.time()
        best_val, best_epoch, iters, curve = train_one(
            model, tr_loader, val_loader, device, args,
            f"{args.roi}/{size}", monitor_loader=monitor_loader,
            on_validation=record_curve,
            tensorboard_writer=tensorboard_writer,
        )
        test_r, _, _ = evaluate(model, test_loader, device)
        tr_r_final, _, _ = evaluate(model, tr_loader, device)
        elapsed = time.time() - t0
        rows.append(dict(
            subject=args.subject, roi=args.roi, init="finetuned",
            train_size=size, seed=args.seed,
            subset_seed=subset_seed,
            n_iters=iters, best_epoch=best_epoch,
            init_val_r=init_val_r, init_test_r=init_test_r,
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
            readout_source_bundle_sha256=readout_bundle,
            seconds=round(elapsed, 1),
        ))
        if args.save_ckpt:
            checkpoint_path = (
                out_dir / f"ckpt_{args.subject}_{args.roi}_finetuned.pt"
            )
            checkpoint_temporary = checkpoint_path.with_name(
                checkpoint_path.name + ".tmp"
            )
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "subject": args.subject,
                    "roi": args.roi,
                    "init": "finetuned",
                    "train_size": size,
                    "seed": args.seed,
                    "subset_seed": subset_seed,
                    "provenance": d["provenance"],
                    "response_sha256": d["provenance"]["response_sha256"],
                    "split_sha256": d["provenance"]["split_sha256"],
                    "readout_source_bundle_sha256": readout_bundle,
                },
                checkpoint_temporary,
            )
            checkpoint_temporary.replace(checkpoint_path)
        log(f"  size={size:4d} | init test {init_test_r:.4f} -> "
            f"test {test_r:.4f} | best epoch {best_epoch:3d} | "
            f"train {tr_r_final:.4f} | {elapsed:.0f}s")
        pd.DataFrame(rows).sort_values("train_size").to_csv(res_path, index=False)
        cur_df = pd.DataFrame(curves)
        if len(cur_df):
            cur_df = cur_df.drop_duplicates(
                subset=["subject", "roi", "init", "train_size", "iter"]
            )
        cur_df.to_csv(cur_path, index=False)
        del model
        torch.cuda.empty_cache()

    if tensorboard_writer is not None:
        tensorboard_writer.close()
    log(f"完成 -> {res_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
