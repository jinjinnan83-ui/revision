#!/usr/bin/env python3
"""Complete 5-model LAION-fMRI ISC & prediction consistency under AdamW / accum 1.

Models:
  1. individual_20k     (20 checkpoints -> 1,492 shared test images)
  2. scratch_5subset    (5 random 300-pair subsets: r_cons computed per subset, then averaged)
  3. finetuned_5subset  (5 random 300-pair subsets: r_cons computed per subset, then averaged)
  4. linear_ensemble    (100 random 300-pair OLS fits: both per-fit mean r_cons and mean-ISC r_cons)
  5. average_ensemble   (zero-shot average of 4 source subjects)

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
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
SEEDS = (20261124, 20261125, 20261126, 20261127, 20261128)
PAIRS = tuple(itertools.combinations(range(5), 2))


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


def exact_mantel_shared_multi(meas_vec: np.ndarray, pred_mats_list: list[dict[str, np.ndarray]], obs: float) -> float:
    """Exact 5! = 120 shared-subject-node Mantel permutation on mean-across-repeats r_cons."""
    node_perms = list(itertools.permutations(range(len(SUBJECTS))))
    ge = 0
    for perm in node_perms:
        p = np.asarray(perm, dtype=np.int64)
        ix = np.ix_(p, p)
        vals = []
        for pm in pred_mats_list:
            pv = np.concatenate([upper(pm[roi][ix]) for roi in ROIS])
            vals.append(corr(meas_vec, pv))
        if float(np.mean(vals)) >= obs - 1e-12:
            ge += 1
    return float(ge / len(node_perms))


def mantel_within_roi_multi(
    meas_vec: np.ndarray,
    pred_mats_list: list[dict[str, np.ndarray]],
    obs: float,
    rng: np.random.Generator,
    n_perm: int,
) -> float:
    n_rep = len(pred_mats_list)
    n_roi = len(ROIS)
    n_pair = len(PAIRS)
    m_z = meas_vec - meas_vec.mean()
    m_z = m_z / np.sqrt(m_z @ m_z)
    pi = np.array([i for i, _ in PAIRS], dtype=np.int64)
    pj = np.array([j for _, j in PAIRS], dtype=np.int64)
    mats = np.stack([[pm[roi] for roi in ROIS] for pm in pred_mats_list], axis=0)  # (R, 4, 5, 5)
    ge = 0
    for _ in range(n_perm):
        pieces = []
        for r_i in range(n_roi):
            p = rng.permutation(len(SUBJECTS))
            pieces.append(mats[:, r_i, p[pi], p[pj]])  # (R, 10)
        v = np.concatenate(pieces, axis=1)  # (R, 40)
        v = v - v.mean(axis=1, keepdims=True)
        rs = (v @ m_z) / np.sqrt((v * v).sum(axis=1))
        if float(rs.mean()) >= obs - 1e-12:
            ge += 1
    return float((1 + ge) / (1 + n_perm))


def pair_label_perm_multi(
    meas_vec: np.ndarray,
    rep_roi_vecs: list[dict[str, np.ndarray]],
    obs: float,
    rng: np.random.Generator,
    n_perm: int,
) -> float:
    n_roi = len(ROIS)
    n_pair = len(PAIRS)
    m_z = meas_vec - meas_vec.mean()
    m_z = m_z / np.sqrt(m_z @ m_z)
    arr = np.stack([[rv[roi] for roi in ROIS] for rv in rep_roi_vecs], axis=0)  # (R, 4, 10)
    ge = 0
    for _ in range(n_perm):
        pieces = [arr[:, r_i, rng.permutation(n_pair)] for r_i in range(n_roi)]
        v = np.concatenate(pieces, axis=1)
        v = v - v.mean(axis=1, keepdims=True)
        rs = (v @ m_z) / np.sqrt((v * v).sum(axis=1))
        if float(rs.mean()) >= obs - 1e-12:
            ge += 1
    return float((1 + ge) / (1 + n_perm))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/isa/Desktop/revision/results/laion_voxelz_v1_adamw_accum1_20261123"),
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/Users/isa/Desktop/revision/data/laion_voxelz_v1_main"),
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    out_dir = args.out or (args.results_root / "paper_stats" / "isc_five_model")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load measured targets
    meta = list(csv.DictReader((args.data_root / "task-images_metadata.csv").open(encoding="utf-8")))
    pos = {r["image_name"]: i for i, r in enumerate(meta)}
    shared = {r["image_name"] for r in meta if r["unique_or_shared"] == "shared"}
    measured = {}
    test_ref = None
    for s in SUBJECTS:
        d = np.load(args.data_root / f"all_nc20/main/roi_responses/{s}.npz", allow_pickle=True)
        labels, resp = d["image_label"], d["responses"].astype(np.float64)
        names = [str(x) for x in d["roi_names"]]
        uniq, inv = np.unique(labels, return_inverse=True)
        trials = {i: np.flatnonzero(inv == i) for i in range(len(uniq))}
        cnt = np.array([len(trials[i]) for i in range(len(uniq))])
        is_sh = np.array([u in shared for u in uniq])
        stim = np.array([pos[u] for u in uniq], dtype=np.int64)
        tidx = np.flatnonzero(is_sh & (cnt >= 2))
        rng_t = np.random.default_rng(0)
        rows = np.array([rng_t.choice(trials[i], size=2, replace=False) for i in tidx])
        timg = stim[tidx]
        if test_ref is None:
            test_ref = timg
        assert np.array_equal(test_ref, timg)
        for roi in ROIS:
            measured[(s, roi)] = resp[:, names.index(roi)][rows].mean(axis=1)

    # Individual, Average, Linear@300
    ind_preds = {}
    for s in SUBJECTS:
        for roi in ROIS:
            ind_preds[(s, roi)] = np.load(args.results_root / f"individual20k/preds/pred_{s}_{roi}.npy")[test_ref].astype(np.float64)

    avg_preds = {}
    lin_preds = {}
    for s in SUBJECTS:
        for roi in ROIS:
            ep = np.load(args.results_root / f"ensemble/parameters/{s}_{roi}.npz", allow_pickle=True)
            srcs = [str(x) for x in ep["source_subjects"]]
            X_test = np.stack([ind_preds[(src, roi)] for src in srcs], axis=1)
            avg_preds[(s, roi)] = X_test.mean(axis=1)
            idx300 = np.flatnonzero(ep["train_sizes"] == 300)
            assert len(idx300) == 100
            lin_preds[(s, roi)] = ep["coefficients"][idx300] @ X_test.T + ep["intercepts"][idx300][:, None]

    # Scratch & Fine-tuned across 5 subsets
    rob_root = args.results_root / "robustness_300"
    rob_preds = {m: {} for m in ("scratch", "finetuned")}
    per_seed_acc = {m: {seed: [] for seed in SEEDS} for m in ("scratch", "finetuned")}
    for seed in SEEDS:
        sd = rob_root / f"seed_{seed}"
        idx = np.load(sd / "isc_predictions/test_image_indices.npy")
        order = {int(v): k for k, v in enumerate(idx)}
        take = np.array([order[int(v)] for v in test_ref])
        for m in ("scratch", "finetuned"):
            tag = "imagenet" if m == "scratch" else "finetuned"
            for s in SUBJECTS:
                for roi in ROIS:
                    p = np.load(sd / f"isc_predictions/{m}/{s}_{roi}.npy").astype(np.float64)[take]
                    rob_preds[m][(seed, s, roi)] = p
                    r_p = corr(p, measured[(s, roi)])
                    csv_path = sd / m / f"res_{s}_{roi}_{tag}.csv"
                    if csv_path.is_file():
                        row = next(csv.DictReader(csv_path.open()))
                        assert abs(r_p - float(row["test_r"])) < 1e-3, (seed, m, s, roi, r_p, row["test_r"])
                    per_seed_acc[m][seed].append(r_p)

    meas_mats = {roi: corr_mat(np.stack([measured[(s, roi)] for s in SUBJECTS])) for roi in ROIS}
    meas_vec = np.concatenate([upper(meas_mats[roi]) for roi in ROIS])

    summary_rows = []
    pair_rows = []
    per_seed_rows = []

    def evaluate_model(name: str, pred_mats_list: list[dict[str, np.ndarray]], acc_list: list[float], seed_labels=None):
        n_rep = len(pred_mats_list)
        rep_roi_vecs = [{roi: upper(pm[roi]) for roi in ROIS} for pm in pred_mats_list]
        rep_r_cons = []
        rep_pred_isc = []
        rep_roi_r = {roi: [] for roi in ROIS}
        for idx_r, rv in enumerate(rep_roi_vecs):
            pv = np.concatenate([rv[roi] for roi in ROIS])
            rc = corr(meas_vec, pv)
            rep_r_cons.append(rc)
            rep_pred_isc.append(float(pv.mean()))
            row_s = None
            if seed_labels is not None:
                row_s = dict(
                    model=name,
                    seed=seed_labels[idx_r],
                    r_cons=rc,
                    predicted_isc_mean=float(pv.mean()),
                    accuracy_mean=float(np.mean(per_seed_acc[name.split("_")[0]][seed_labels[idx_r]])),
                )
            for roi in ROIS:
                rr = corr(upper(meas_mats[roi]), rv[roi])
                rep_roi_r[roi].append(rr)
                if row_s is not None:
                    row_s[f"r_{roi}"] = rr
            if row_s is not None:
                per_seed_rows.append(row_s)

        r_cons_mean = float(np.mean(rep_r_cons))
        r_cons_sd = float(np.std(rep_r_cons, ddof=1)) if n_rep > 1 else 0.0
        r_cons_min = float(np.min(rep_r_cons))
        r_cons_max = float(np.max(rep_r_cons))

        mean_isc_by_roi = {
            roi: np.mean(np.stack([rv[roi] for rv in rep_roi_vecs], axis=0), axis=0) for roi in ROIS
        }
        sd_isc_by_roi = {
            roi: (np.std(np.stack([rv[roi] for rv in rep_roi_vecs], axis=0), axis=0, ddof=1) if n_rep > 1 else np.zeros(len(PAIRS)))
            for roi in ROIS
        }
        r_cons_of_mean_isc = corr(meas_vec, np.concatenate([mean_isc_by_roi[roi] for roi in ROIS]))

        p_mantel_shared = exact_mantel_shared_multi(meas_vec, pred_mats_list, r_cons_mean)
        p_mantel_within = mantel_within_roi_multi(meas_vec, pred_mats_list, r_cons_mean, rng, args.n_perm)
        p_pair = pair_label_perm_multi(meas_vec, rep_roi_vecs, r_cons_mean, rng, args.n_perm)

        row = dict(
            dataset="laion",
            model=name,
            n_repeats=n_rep,
            n_subjects=5,
            r_cons_mean=r_cons_mean,
            r_cons_sd=r_cons_sd,
            r_cons_min=r_cons_min,
            r_cons_max=r_cons_max,
            r_cons_of_mean_isc=r_cons_of_mean_isc,
            predicted_isc_mean=float(np.mean(rep_pred_isc)),
            measured_isc_mean=float(meas_vec.mean()),
            accuracy_mean=float(np.mean(acc_list)),
            p_mantel_exact_shared=p_mantel_shared,
            p_mantel_within_roi=p_mantel_within,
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

    evaluate_model(
        "individual_20k",
        [{roi: corr_mat(np.stack([ind_preds[(s, roi)] for s in SUBJECTS])) for roi in ROIS}],
        [corr(ind_preds[(s, roi)], measured[(s, roi)]) for s in SUBJECTS for roi in ROIS],
    )
    evaluate_model(
        "scratch_5subset",
        [{roi: corr_mat(np.stack([rob_preds["scratch"][(seed, s, roi)] for s in SUBJECTS])) for roi in ROIS} for seed in SEEDS],
        [corr(rob_preds["scratch"][(seed, s, roi)], measured[(s, roi)]) for seed in SEEDS for s in SUBJECTS for roi in ROIS],
        seed_labels=SEEDS,
    )
    evaluate_model(
        "finetuned_5subset",
        [{roi: corr_mat(np.stack([rob_preds["finetuned"][(seed, s, roi)] for s in SUBJECTS])) for roi in ROIS} for seed in SEEDS],
        [corr(rob_preds["finetuned"][(seed, s, roi)], measured[(s, roi)]) for seed in SEEDS for s in SUBJECTS for roi in ROIS],
        seed_labels=SEEDS,
    )
    evaluate_model(
        "linear_ensemble",
        [{roi: corr_mat(np.stack([lin_preds[(s, roi)][k] for s in SUBJECTS])) for roi in ROIS} for k in range(100)],
        [corr(lin_preds[(s, roi)][k], measured[(s, roi)]) for k in range(100) for s in SUBJECTS for roi in ROIS],
    )
    evaluate_model(
        "average_ensemble",
        [{roi: corr_mat(np.stack([avg_preds[(s, roi)] for s in SUBJECTS])) for roi in ROIS}],
        [corr(avg_preds[(s, roi)], measured[(s, roi)]) for s in SUBJECTS for roi in ROIS],
    )

    p_ms = np.array([r["p_mantel_exact_shared"] for r in summary_rows])
    p_mw = np.array([r["p_mantel_within_roi"] for r in summary_rows])
    p_pl = np.array([r["p_pair_label_perm"] for r in summary_rows])
    q_ms, q_mw, q_pl = bh_fdr(p_ms), bh_fdr(p_mw), bh_fdr(p_pl)
    for idx, r in enumerate(summary_rows):
        r["q_mantel_shared_bh_5model"] = float(q_ms[idx])
        r["p_mantel_shared_bonf_5model"] = float(min(1.0, p_ms[idx] * len(summary_rows)))
        r["q_mantel_within_bh_5model"] = float(q_mw[idx])
        r["q_pair_bh_5model"] = float(q_pl[idx])

    for name, rows in (
        ("laion_isc_five_model_summary.csv", summary_rows),
        ("laion_isc_five_model_pairs.csv", pair_rows),
        ("laion_isc_subset_per_seed.csv", per_seed_rows),
    ):
        with (out_dir / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (out_dir / "manifest.json").write_text(
        json.dumps(dict(dataset="laion", seeds=SEEDS, n_perm=args.n_perm, rng_seed=args.seed), indent=2)
    )
    for r in summary_rows:
        print(
            f"{r['model']:18s} | r_cons={r['r_cons_mean']:.4f} (SD={r['r_cons_sd']:.4f}, "
            f"range={r['r_cons_min']:.4f}..{r['r_cons_max']:.4f}) | meanISC_r={r['r_cons_of_mean_isc']:.4f} | "
            f"pred_ISC={r['predicted_isc_mean']:.4f} | acc={r['accuracy_mean']:.4f} | "
            f"p_mantel_sh={r['p_mantel_exact_shared']:.4f} (q={r['q_mantel_shared_bh_5model']:.4f}) | "
            f"p_pair={r['p_pair_label_perm']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
