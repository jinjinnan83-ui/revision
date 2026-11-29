#!/usr/bin/env python3
"""Complete 5-model NSD ISC & prediction consistency under AdamW / accum 1.

Models:
  1. individual_20k     (32 checkpoints -> 766 shared test images)
  2. scratch            (5 random 300-pair subsets: r_cons computed per subset, then averaged)
  3. finetuned          (5 random 300-pair subsets: r_cons computed per subset, then averaged)
  4. linear_ensemble    (100 random 300-pair OLS fits: both per-fit mean r_cons and mean-ISC r_cons)
  5. average_ensemble   (zero-shot average of 7 source subjects)

Pure numpy + stdlib.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROIS = ("V1v", "FFA1", "EBA", "PPA")
SUBJECTS = tuple(f"S{i}" for i in range(1, 9))
SEEDS = (20261124, 20261125, 20261126, 20261127, 20261128)
PAIRS = tuple(itertools.combinations(range(8), 2))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def corr_mat(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=1, keepdims=True)
    x = x / np.sqrt((x * x).sum(axis=1, keepdims=True))
    return x @ x.T


def upper(m: np.ndarray) -> np.ndarray:
    return np.array([m[i, j] for i, j in PAIRS], dtype=np.float64)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return np.minimum(1.0, q)


def exact_mantel_shared_single(meas_vec: np.ndarray, pred_mats: dict[str, np.ndarray], obs: float) -> float:
    """Exact 8! = 40,320 shared-subject-node Mantel permutation (vectorized)."""
    n_roi = len(ROIS)
    n_pair = len(PAIRS)
    m_z = meas_vec - meas_vec.mean()
    m_z = m_z / np.sqrt(m_z @ m_z)
    # Precompute pair index arrays
    pi = np.array([i for i, _ in PAIRS], dtype=np.int64)
    pj = np.array([j for _, j in PAIRS], dtype=np.int64)
    mats = np.stack([pred_mats[roi] for roi in ROIS], axis=0)  # (4, 8, 8)

    ge = 0
    total = 0
    batch_perms = []
    for perm in itertools.permutations(range(8)):
        batch_perms.append(perm)
        if len(batch_perms) == 4032:
            P = np.asarray(batch_perms, dtype=np.int64)  # (B, 8)
            idx_i = P[:, pi]  # (B, 28)
            idx_j = P[:, pj]  # (B, 28)
            # Gather across 4 ROIs -> (B, 4, 28) -> (B, 112)
            vals = mats[:, idx_i, idx_j].transpose(1, 0, 2).reshape(len(P), n_roi * n_pair)
            vals = vals - vals.mean(axis=1, keepdims=True)
            denom = np.sqrt((vals * vals).sum(axis=1))
            rs = (vals @ m_z) / denom
            ge += int(np.sum(rs >= obs - 1e-12))
            total += len(P)
            batch_perms.clear()
    if batch_perms:
        P = np.asarray(batch_perms, dtype=np.int64)
        idx_i = P[:, pi]
        idx_j = P[:, pj]
        vals = mats[:, idx_i, idx_j].transpose(1, 0, 2).reshape(len(P), n_roi * n_pair)
        vals = vals - vals.mean(axis=1, keepdims=True)
        denom = np.sqrt((vals * vals).sum(axis=1))
        rs = (vals @ m_z) / denom
        ge += int(np.sum(rs >= obs - 1e-12))
        total += len(P)
    assert total == 40320
    return float(ge / total)


def exact_mantel_shared_multi(meas_vec: np.ndarray, pred_mats_list: list[dict[str, np.ndarray]], obs: float) -> float:
    """Exact 8! = 40,320 shared-subject-node Mantel on mean-across-repeats r_cons (vectorized)."""
    n_rep = len(pred_mats_list)
    n_roi = len(ROIS)
    n_pair = len(PAIRS)
    m_z = meas_vec - meas_vec.mean()
    m_z = m_z / np.sqrt(m_z @ m_z)
    pi = np.array([i for i, _ in PAIRS], dtype=np.int64)
    pj = np.array([j for _, j in PAIRS], dtype=np.int64)
    # shape (R, 4, 8, 8)
    mats = np.stack([[pm[roi] for roi in ROIS] for pm in pred_mats_list], axis=0)

    ge = 0
    total = 0
    batch_size = 2016 if n_rep <= 10 else 252
    batch_perms = []
    for perm in itertools.permutations(range(8)):
        batch_perms.append(perm)
        if len(batch_perms) == batch_size:
            P = np.asarray(batch_perms, dtype=np.int64)
            idx_i = P[:, pi]
            idx_j = P[:, pj]
            # (R, 4, B, 28) -> (B, R, 112)
            vals = mats[:, :, idx_i, idx_j].transpose(2, 0, 1, 3).reshape(len(P), n_rep, n_roi * n_pair)
            vals = vals - vals.mean(axis=2, keepdims=True)
            denom = np.sqrt((vals * vals).sum(axis=2))
            rs = (vals @ m_z) / denom  # (B, R)
            mean_rs = rs.mean(axis=1)
            ge += int(np.sum(mean_rs >= obs - 1e-12))
            total += len(P)
            batch_perms.clear()
    if batch_perms:
        P = np.asarray(batch_perms, dtype=np.int64)
        idx_i = P[:, pi]
        idx_j = P[:, pj]
        vals = mats[:, :, idx_i, idx_j].transpose(2, 0, 1, 3).reshape(len(P), n_rep, n_roi * n_pair)
        vals = vals - vals.mean(axis=2, keepdims=True)
        denom = np.sqrt((vals * vals).sum(axis=2))
        rs = (vals @ m_z) / denom
        mean_rs = rs.mean(axis=1)
        ge += int(np.sum(mean_rs >= obs - 1e-12))
        total += len(P)
    assert total == 40320
    return float(ge / total)


def pair_label_perm_multi(
    meas_vec: np.ndarray,
    rep_roi_vecs: list[dict[str, np.ndarray]],
    obs: float,
    rng: np.random.Generator,
    n_perm: int,
) -> float:
    n_rep = len(rep_roi_vecs)
    n_roi = len(ROIS)
    n_pair = len(PAIRS)
    m_z = meas_vec - meas_vec.mean()
    m_z = m_z / np.sqrt(m_z @ m_z)
    arr = np.stack([[rv[roi] for roi in ROIS] for rv in rep_roi_vecs], axis=0)  # (R, 4, 28)
    ge = 0
    for _ in range(n_perm):
        pieces = [arr[:, r_i, rng.permutation(n_pair)] for r_i in range(n_roi)]
        v = np.concatenate(pieces, axis=1)  # (R, 112)
        v = v - v.mean(axis=1, keepdims=True)
        rs = (v @ m_z) / np.sqrt((v * v).sum(axis=1))
        if rs.mean() >= obs - 1e-12:
            ge += 1
    return float((1 + ge) / (1 + n_perm))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/Users/isa/Desktop/revision/results/nsd_individual20k_adamw_accum1_20261123"),
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    out_dir = args.out or (args.root / "isc_five_model")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load measured targets & Individual-20K, Linear@300, Average@0
    measured = {}
    ind_preds = {}
    avg_preds = {}
    lin_preds = {}  # (100, 766)
    for s in SUBJECTS:
        for roi in ROIS:
            d_ind = np.load(args.root / f"isc_predictions/individual/{s}_{roi}.npz")
            y = d_ind["test_true"].astype(np.float64).ravel()
            measured[(s, roi)] = y
            ind_preds[(s, roi)] = d_ind["pred"].astype(np.float64).ravel()

            d_avg = np.load(args.root / f"ensemble/average/{s}_{roi}/average.npz")
            assert np.allclose(y, d_avg["test_true"].astype(np.float64).ravel(), atol=1e-5)
            avg_preds[(s, roi)] = d_avg["pred"].astype(np.float64).ravel()

            d_lin = np.load(args.root / f"ensemble/linear/{s}_{roi}/size300.npz")
            assert np.allclose(y, d_lin["test_true"].astype(np.float64).ravel(), atol=1e-5)
            lin_preds[(s, roi)] = d_lin["pred"].astype(np.float64)

    # Load Scratch & Fine-tuned across 5 subsets
    rob_preds = {m: {} for m in ("scratch", "finetuned")}
    for seed in SEEDS:
        for m in ("scratch", "finetuned"):
            for s in SUBJECTS:
                for roi in ROIS:
                    d = args.root / f"robustness_300/seed_{seed}/predictions/{m}/{s}_{roi}"
                    y2 = np.load(d / "size300_test_true.npy").astype(np.float64).ravel()
                    assert np.allclose(measured[(s, roi)], y2, atol=1e-5)
                    rob_preds[m][(seed, s, roi)] = np.load(d / "size300_test_pred.npy").astype(np.float64).ravel()

    meas_mats = {roi: corr_mat(np.stack([measured[(s, roi)] for s in SUBJECTS])) for roi in ROIS}
    meas_vec = np.concatenate([upper(meas_mats[roi]) for roi in ROIS])

    summary_rows = []
    pair_rows = []

    def evaluate_model(name: str, pred_mats_list: list[dict[str, np.ndarray]], acc_list: list[float]):
        n_rep = len(pred_mats_list)
        rep_roi_vecs = [{roi: upper(pm[roi]) for roi in ROIS} for pm in pred_mats_list]
        rep_r_cons = []
        rep_pred_isc = []
        rep_roi_r = {roi: [] for roi in ROIS}
        for rv in rep_roi_vecs:
            pv = np.concatenate([rv[roi] for roi in ROIS])
            rep_r_cons.append(corr(meas_vec, pv))
            rep_pred_isc.append(float(pv.mean()))
            for roi in ROIS:
                rep_roi_r[roi].append(corr(upper(meas_mats[roi]), rv[roi]))

        r_cons_mean = float(np.mean(rep_r_cons))
        r_cons_sd = float(np.std(rep_r_cons, ddof=1)) if n_rep > 1 else 0.0
        r_cons_min = float(np.min(rep_r_cons))
        r_cons_max = float(np.max(rep_r_cons))

        # Mean predicted ISC vector across repeats (for scatter plots & comparison)
        mean_isc_by_roi = {
            roi: np.mean(np.stack([rv[roi] for rv in rep_roi_vecs], axis=0), axis=0) for roi in ROIS
        }
        sd_isc_by_roi = {
            roi: (np.std(np.stack([rv[roi] for rv in rep_roi_vecs], axis=0), axis=0, ddof=1) if n_rep > 1 else np.zeros(len(PAIRS)))
            for roi in ROIS
        }
        r_cons_of_mean_isc = corr(meas_vec, np.concatenate([mean_isc_by_roi[roi] for roi in ROIS]))

        # Exact 40,320 shared-node Mantel on mean-across-repeats r_cons
        if n_rep == 1:
            p_mantel = exact_mantel_shared_single(meas_vec, pred_mats_list[0], r_cons_mean)
        else:
            p_mantel = exact_mantel_shared_multi(meas_vec, pred_mats_list, r_cons_mean)

        # Within-ROI pair-label permutation
        p_pair = pair_label_perm_multi(meas_vec, rep_roi_vecs, r_cons_mean, rng, args.n_perm)

        row = dict(
            dataset="nsd",
            model=name,
            n_repeats=n_rep,
            n_subjects=8,
            r_cons_mean=r_cons_mean,
            r_cons_sd=r_cons_sd,
            r_cons_min=r_cons_min,
            r_cons_max=r_cons_max,
            r_cons_of_mean_isc=r_cons_of_mean_isc,
            predicted_isc_mean=float(np.mean(rep_pred_isc)),
            measured_isc_mean=float(meas_vec.mean()),
            accuracy_mean=float(np.mean(acc_list)),
            p_mantel_exact_shared=p_mantel,
            p_pair_label_perm=p_pair,
        )
        for roi in ROIS:
            row[f"r_{roi}_mean"] = float(np.mean(rep_roi_r[roi]))
        summary_rows.append(row)

        for roi in ROIS:
            m_roi = upper(meas_mats[roi])
            for p_idx, (i, j) in enumerate(PAIRS):
                pair_rows.append(
                    dict(
                        model=name,
                        roi=roi,
                        subject_a=SUBJECTS[i],
                        subject_b=SUBJECTS[j],
                        isc_measurement=float(m_roi[p_idx]),
                        isc_prediction=float(mean_isc_by_roi[roi][p_idx]),
                        isc_prediction_sd=float(sd_isc_by_roi[roi][p_idx]),
                    )
                )

    # 1. Individual-20K
    evaluate_model(
        "individual_20k",
        [{roi: corr_mat(np.stack([ind_preds[(s, roi)] for s in SUBJECTS])) for roi in ROIS}],
        [corr(ind_preds[(s, roi)], measured[(s, roi)]) for s in SUBJECTS for roi in ROIS],
    )
    # 2. Scratch (5 subsets)
    evaluate_model(
        "scratch_5subset",
        [{roi: corr_mat(np.stack([rob_preds["scratch"][(seed, s, roi)] for s in SUBJECTS])) for roi in ROIS} for seed in SEEDS],
        [corr(rob_preds["scratch"][(seed, s, roi)], measured[(s, roi)]) for seed in SEEDS for s in SUBJECTS for roi in ROIS],
    )
    # 3. Fine-tuned (5 subsets)
    evaluate_model(
        "finetuned_5subset",
        [{roi: corr_mat(np.stack([rob_preds["finetuned"][(seed, s, roi)] for s in SUBJECTS])) for roi in ROIS} for seed in SEEDS],
        [corr(rob_preds["finetuned"][(seed, s, roi)], measured[(s, roi)]) for seed in SEEDS for s in SUBJECTS for roi in ROIS],
    )
    # 4. Linear @300 (100 fits)
    evaluate_model(
        "linear_ensemble",
        [{roi: corr_mat(np.stack([lin_preds[(s, roi)][k] for s in SUBJECTS])) for roi in ROIS} for k in range(100)],
        [corr(lin_preds[(s, roi)][k], measured[(s, roi)]) for k in range(100) for s in SUBJECTS for roi in ROIS],
    )
    # 5. Average @0
    evaluate_model(
        "average_ensemble",
        [{roi: corr_mat(np.stack([avg_preds[(s, roi)] for s in SUBJECTS])) for roi in ROIS}],
        [corr(avg_preds[(s, roi)], measured[(s, roi)]) for s in SUBJECTS for roi in ROIS],
    )

    # 5-model BH-FDR and Bonferroni
    p_m = np.array([r["p_mantel_exact_shared"] for r in summary_rows])
    p_p = np.array([r["p_pair_label_perm"] for r in summary_rows])
    q_m = bh_fdr(p_m)
    q_p = bh_fdr(p_p)
    for idx, r in enumerate(summary_rows):
        r["q_mantel_bh_5model"] = float(q_m[idx])
        r["p_mantel_bonf_5model"] = float(min(1.0, p_m[idx] * len(summary_rows)))
        r["q_pair_bh_5model"] = float(q_p[idx])
        r["p_pair_bonf_5model"] = float(min(1.0, p_p[idx] * len(summary_rows)))

    with (out_dir / "nsd_isc_five_model_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (out_dir / "nsd_isc_five_model_pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)
    (out_dir / "manifest.json").write_text(
        json.dumps(dict(dataset="nsd", seeds=SEEDS, n_perm=args.n_perm, rng_seed=args.seed), indent=2)
    )
    for r in summary_rows:
        print(
            f"{r['model']:18s} | r_cons={r['r_cons_mean']:.4f} (SD={r['r_cons_sd']:.4f}, "
            f"range={r['r_cons_min']:.4f}..{r['r_cons_max']:.4f}) | meanISC_r={r['r_cons_of_mean_isc']:.4f} | "
            f"pred_ISC={r['predicted_isc_mean']:.4f} | acc={r['accuracy_mean']:.4f} | "
            f"p_mantel={r['p_mantel_exact_shared']:.5f} (q={r['q_mantel_bh_5model']:.5f}) | "
            f"p_pair={r['p_pair_label_perm']:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
