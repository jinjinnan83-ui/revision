"""linear ensemble 与 average ensemble（论文的第三、四个模型）。

原理
----
不同被试看同一张图，脑反应相关。于是不必为新被试训练一个 23.5M 参数的网络，
只用其他被试**已训练好**的 individual-20K 模型的预测，学一个极小的线性映射：

    r̂_i(S) = β0 + Σ_{j≠i} β_j · r̂_j(S)

  linear ensemble ：用 OLS 在目标被试的 `train_size` 对上拟合 β（K−1 个系数 + 截距）
  average ensemble：完全不拟合，直接取 K−1 个预测的算术平均

论文原文
--------
  "The linear ensemble weights were fitted via ordinary least squares using
   randomly selected samples (number equals to train size) from the original
   20K training set."
  "The average ensemble model ... there is no model fitting involved—it merely
   averages the predicted responses"

注意：整个过程中**不修改任何神经网络权重**，其他被试的模型只做前向。

用法（服务器上，先跑 gen_individual_predictions.py）：
    ~/pytorch/bin/python exp_ensemble.py \
        --pred_dir ~/projects/revision/results/laion_voxelz_v1/main/individual20k/preds \
        --out_dir  ~/projects/revision/results/laion_voxelz_v1/main/ensemble
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).parent))
from common import analysis_units, provenance_v2  # noqa: E402
from exp_scratch_model import SIZES, build_data  # noqa: E402
from training_utils import (
    load_json,
    run_manifest_path_for_responses,
    sha256_file,
)  # noqa: E402

SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
ROIS = ["V1v", "FFA1", "EBA", "PPA"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, help="gen_individual_predictions.py 的输出目录")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS)
    ap.add_argument("--rois", nargs="+", choices=ROIS, default=ROIS)
    ap.add_argument("--train_sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--n_repeats", type=int, default=100,
                    help="每个规模的随机子集重复次数；repeat=0 与 scratch 用同一套子集")
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--response_dir",
        default=None,
        help="Optional directory containing participant-level response NPZ files.",
    )
    ap.add_argument("--analysis-units", type=Path, default=None)
    ap.add_argument("--run-manifest", type=Path, default=None)
    args = ap.parse_args()

    pred_dir, out_dir = Path(args.pred_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.response_dir is None:
        raise ValueError("--response_dir is required for provenance-v2 ensembles")
    run_manifest_path = (
        args.run_manifest
        if args.run_manifest is not None
        else run_manifest_path_for_responses(args.response_dir)
    )
    run_manifest = provenance_v2.validate_manifest(load_json(run_manifest_path))
    sizes = [int(s) for s in args.train_sizes.split(",")]
    if args.n_repeats < 2:
        raise ValueError("n_repeats must be at least 2")
    stimuli = np.load(
        Path.home() / "projects/revision/data/laion/stimuli_227.npy",
        mmap_mode="r",
    )
    n_images = len(stimuli)
    stimuli_sha256 = sha256_file(
        Path.home() / "projects/revision/data/laion/stimuli_227.npy"
    )
    status_rows = []
    if args.analysis_units is not None:
        unit_rows = analysis_units.read_path(args.analysis_units)
        status_by_target = {
            (row["subject"], row["target_key"]): row for row in unit_rows
        }
    else:
        status_by_target = {}

    # 先把所有预测读进内存（每个 25052 float32 ≈ 100 KB）
    available = {}
    prediction_metadata = {}
    for subj in args.subjects:
        for roi in args.rois:
            p = pred_dir / f"pred_{subj}_{roi}.npy"
            metadata_path = pred_dir / f"pred_{subj}_{roi}.json"
            if not p.exists() or not metadata_path.exists():
                continue
            metadata = load_json(metadata_path)
            checkpoint_path = Path(metadata["checkpoint_path"])
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Prediction source checkpoint no longer exists: {checkpoint_path}"
                )
            if metadata["checkpoint_sha256"] != sha256_file(checkpoint_path):
                raise RuntimeError(
                    f"Prediction {p} was generated from a different checkpoint"
                )
            if metadata["prediction_sha256"] != sha256_file(p):
                raise RuntimeError(f"Prediction cache checksum mismatch: {p}")
            prediction = np.load(p)
            if prediction.shape != (n_images,):
                raise RuntimeError(
                    f"{p}: expected shape {(n_images,)}, found {prediction.shape}"
                )
            if not np.isfinite(prediction).all():
                raise RuntimeError(f"{p}: non-finite predictions")
            available[(subj, roi)] = prediction
            prediction_metadata[(subj, roi)] = metadata
    log(f"已加载 {len(available)} 个 individual-20K 模型的预测")

    rows = []
    parameter_records: dict[tuple[str, str], dict[str, list]] = {}
    for roi in args.rois:
        for subj in args.subjects:
            sources = [s for s in args.subjects if s != subj and (s, roi) in available]
            expected_sources = [s for s in args.subjects if s != subj]
            target_key = f"main:{roi}"
            target_status = status_by_target.get((subj, target_key))
            if status_by_target and target_status is None:
                raise RuntimeError(
                    f"analysis_units is missing {subj}/{target_key}"
                )
            if target_status is not None and target_status["analysis_status"] != "eligible":
                status_rows.append(
                    {
                        "subject": subj,
                        "roi": roi,
                        "model": "linear/average",
                        "status": "target_unavailable",
                        "reason": target_status["analysis_status"],
                        "n_sources": 0,
                    }
                )
                continue
            if sources != expected_sources:
                missing = sorted(set(expected_sources) - set(sources))
                status_rows.append(
                    {
                        "subject": subj,
                        "roi": roi,
                        "model": "linear/average",
                        "status": "source_unavailable",
                        "reason": f"missing sources: {missing}",
                        "n_sources": len(sources),
                    }
                )
                continue
            for source in sources:
                metadata = prediction_metadata[(source, roi)]
                if metadata.get("manifest_sha256") != run_manifest["manifest_sha256"]:
                    raise RuntimeError(
                        f"{source}/{roi}: prediction protocol manifest differs"
                    )
                if metadata.get("stimuli_sha256") != stimuli_sha256:
                    raise RuntimeError(
                        f"{source}/{roi}: prediction stimuli hash differs"
                    )

            d = build_data(
                subj,
                roi,
                args.n_val,
                args.seed,
                response_dir=args.response_dir,
            )
            train_img, train_y = d["train_img"], d["train_y"]
            test_img, test_y = d["test_img"], d["test_y"]

            X_train = np.stack([available[(s, roi)][train_img] for s in sources], axis=1)
            X_test = np.stack([available[(s, roi)][test_img] for s in sources], axis=1)

            # ---- average ensemble：不拟合，直接平均（论文里画在 training size = 0）----
            r_avg = pearsonr(X_test.mean(axis=1), test_y)[0]
            rows.append(dict(subject=subj, roi=roi, model="average", train_size=0,
                             repeat=0, n_sources=len(sources), r=r_avg,
                             beta="", intercept=np.nan,
                             manifest_sha256=run_manifest["manifest_sha256"]))

            # ---- linear ensemble：per-size OLS ----
            current_parameters = parameter_records.setdefault(
                (subj, roi),
                {
                    "source_subjects": np.asarray(sources),
                    "train_sizes": [],
                    "coefficients": [],
                    "intercepts": [],
                    "seeds": [],
                    "selected_rows": [],
                },
            )
            for size in sizes:
                if size > len(train_img):
                    continue
                for repeat in range(args.n_repeats):
                    # repeat 0 沿用 scratch 的那套嵌套子集，便于配对比较
                    seed = args.seed + 7 if repeat == 0 else 1000 + repeat
                    perm = np.random.default_rng(seed).permutation(len(train_img))
                    sel = perm[:size]
                    reg = LinearRegression().fit(X_train[sel], train_y[sel])
                    r = pearsonr(reg.predict(X_test), test_y)[0]
                    rows.append(dict(
                        subject=subj, roi=roi, model="linear", train_size=size,
                        repeat=repeat, n_sources=len(sources), r=r,
                        beta=",".join(f"{b:.4f}" for b in reg.coef_),
                        intercept=float(reg.intercept_),
                        manifest_sha256=run_manifest["manifest_sha256"]))
                    current_parameters["train_sizes"].append(size)
                    current_parameters["coefficients"].append(
                        np.asarray(reg.coef_, dtype=np.float64)
                    )
                    current_parameters["intercepts"].append(
                        float(reg.intercept_)
                    )
                    current_parameters["seeds"].append(seed)
                    current_parameters["selected_rows"].append(
                        sel.astype(np.int64)
                    )
            log(f"{subj} {roi}: 来源 {len(sources)} 个 | average r {r_avg:.4f}")

    cols = ["subject", "roi", "model", "train_size", "repeat", "n_sources", "r",
            "beta", "intercept", "manifest_sha256"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out_dir / "ensemble_results.csv", index=False)
    pd.DataFrame(
        status_rows,
        columns=("subject", "roi", "model", "status", "reason", "n_sources"),
    ).to_csv(out_dir / "ensemble_status.csv", index=False)
    parameters_dir = out_dir / "parameters"
    parameters_dir.mkdir(parents=True, exist_ok=True)
    for (subject, roi), values in parameter_records.items():
        if not values["coefficients"]:
            continue
        np.savez_compressed(
            parameters_dir / f"{subject}_{roi}.npz",
            source_subjects=values["source_subjects"],
            train_sizes=np.asarray(values["train_sizes"], dtype=np.int64),
            coefficients=np.stack(values["coefficients"]),
            intercepts=np.asarray(values["intercepts"], dtype=np.float64),
            seeds=np.asarray(values["seeds"], dtype=np.int64),
            selected_rows=np.concatenate(values["selected_rows"]).astype(np.int64),
            selected_row_offsets=np.concatenate(
                [
                    np.asarray([0], dtype=np.int64),
                    np.cumsum(
                        [len(rows) for rows in values["selected_rows"]],
                        dtype=np.int64,
                    ),
                ]
            ),
            n_repeats=args.n_repeats,
        )
    if df.empty:
        log("没有可用的组合（来源模型不足），未产生结果")
        return 0

    print()
    print("=" * 78)
    print("average ensemble（train size = 0，5 名被试）")
    print("=" * 78)
    a = df[df.model == "average"]
    print("%-6s %-10s %-10s" % ("ROI", "均值 r", "被试数"))
    for roi in args.rois:
        g = a[a.roi == roi]
        if len(g):
            print("%-6s %-10.4f %-10d" % (roi, g.r.mean(), len(g)))

    print()
    print("=" * 78)
    print("linear ensemble（repeat 0 = 与 scratch 同一子集）")
    print("=" * 78)
    lin = df[(df.model == "linear") & (df.repeat == 0)]
    piv = lin.pivot_table(index="train_size", columns="roi", values="r", aggfunc="mean")
    print(piv.reindex(columns=[r for r in args.rois if r in piv.columns]).round(4))

    print()
    print("→", out_dir / "ensemble_results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
