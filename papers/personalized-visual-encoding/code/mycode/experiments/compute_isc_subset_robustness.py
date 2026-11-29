#!/usr/bin/env python3
"""ISC prediction consistency for Scratch / Fine-tuned @300 across five random 300-pair subsets.

Estimand: r_cons is computed SEPARATELY within each subset (seed), then averaged across
the five subsets (mean, SD, min, max). Predictions are never averaged across subsets.

Inference (on the across-subset mean r_cons):
  * exact shared-subject-node Mantel permutation (same node permutation applied to all ROIs
    and all subsets; LAION 5! = 120, NSD 8! = 40,320), one-sided;
  * within-ROI pair-label permutation (10,000), one-sided, for comparability with earlier scripts.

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
SEEDS = (20261124, 20261125, 20261126, 20261127, 20261128)
MODELS = ("scratch", "finetuned")


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def corr_mat(x):
    x = x - x.mean(axis=1, keepdims=True)
    x = x / np.sqrt((x * x).sum(axis=1, keepdims=True))
    return x @ x.T


def upper(m, pairs):
    return np.array([m[i, j] for i, j in pairs])


def load_laion(root: Path, data_root: Path):
    subjects = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
    meta = list(csv.DictReader((data_root / "task-images_metadata.csv").open(encoding="utf-8")))
    pos = {r["image_name"]: i for i, r in enumerate(meta)}
    shared = {r["image_name"] for r in meta if r["unique_or_shared"] == "shared"}
    measured, test_ref = {}, None
    for s in subjects:
        d = np.load(data_root / f"all_nc20/main/roi_responses/{s}.npz", allow_pickle=True)
        labels, resp = d["image_label"], d["responses"].astype(np.float64)
        names = [str(x) for x in d["roi_names"]]
        uniq, inv = np.unique(labels, return_inverse=True)
        trials = {i: np.flatnonzero(inv == i) for i in range(len(uniq))}
        cnt = np.array([len(trials[i]) for i in range(len(uniq))])
        is_sh = np.array([u in shared for u in uniq])
        stim = np.array([pos[u] for u in uniq], dtype=np.int64)
        tidx = np.flatnonzero(is_sh & (cnt >= 2))
        rng = np.random.default_rng(0)
        rows = np.array([rng.choice(trials[i], size=2, replace=False) for i in tidx])
        timg = stim[tidx]
        if test_ref is None:
            test_ref = timg
        assert np.array_equal(test_ref, timg)
        for roi in ROIS:
            measured[(s, roi)] = resp[:, names.index(roi)][rows].mean(axis=1)
    preds, acc_rows = {}, []
    for seed in SEEDS:
        sd = root / f"seed_{seed}"
        idx = np.load(sd / "isc_predictions/test_image_indices.npy")
        order = {int(v): k for k, v in enumerate(idx)}
        take = np.array([order[int(v)] for v in test_ref])
        for m in MODELS:
            tag = "imagenet" if m == "scratch" else "finetuned"
            for s in subjects:
                for roi in ROIS:
                    p = np.load(sd / f"isc_predictions/{m}/{s}_{roi}.npy").astype(np.float64)[take]
                    preds[(seed, m, s, roi)] = p
                    r = corr(p, measured[(s, roi)])
                    row = next(csv.DictReader((sd / m / f"res_{s}_{roi}_{tag}.csv").open()))
                    acc_rows.append(dict(seed=seed, model=m, subject=s, roi=roi, r_from_pred=r,
                                         r_from_csv=float(row["test_r"])))
    return subjects, measured, preds, acc_rows


def load_nsd(root: Path):
    subjects = [f"S{i}" for i in range(1, 9)]
    measured, preds, acc_rows = {}, {}, []
    for seed in SEEDS:
        for m in MODELS:
            for s in subjects:
                for roi in ROIS:
                    d = root / f"seed_{seed}/predictions/{m}/{s}_{roi}"
                    y = np.load(d / "size300_test_true.npy").astype(np.float64).ravel()
                    p = np.load(d / "size300_test_pred.npy").astype(np.float64).ravel()
                    if (s, roi) in measured:
                        assert np.allclose(measured[(s, roi)], y), (seed, m, s, roi)
                    else:
                        measured[(s, roi)] = y
                    preds[(seed, m, s, roi)] = p
                    acc_rows.append(dict(seed=seed, model=m, subject=s, roi=roi,
                                         r_from_pred=corr(p, y), r_from_csv=float("nan")))
    return subjects, measured, preds, acc_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("laion", "nsd"), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261125)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    if a.dataset == "laion":
        subjects, measured, preds, acc = load_laion(a.root, a.data_root)
    else:
        subjects, measured, preds, acc = load_nsd(a.root)
    n = len(subjects)
    pairs = list(itertools.combinations(range(n), 2))
    meas_mats = {roi: corr_mat(np.stack([measured[(s, roi)] for s in subjects])) for roi in ROIS}
    meas_vec = np.concatenate([upper(meas_mats[roi], pairs) for roi in ROIS])

    # accuracy table + check
    for r in acc:
        if np.isfinite(r["r_from_csv"]):
            assert abs(r["r_from_pred"] - r["r_from_csv"]) < 1e-3, r
    with (a.out / "subset_accuracy.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(acc[0].keys())); w.writeheader(); w.writerows(acc)

    summary, per_seed_rows = [], []
    node_perms = list(itertools.permutations(range(n)))
    for m in MODELS:
        pred_mats = {(seed, roi): corr_mat(np.stack([preds[(seed, m, s, roi)] for s in subjects]))
                     for seed in SEEDS for roi in ROIS}
        seed_r, seed_roi_r, seed_pred_isc = [], {roi: [] for roi in ROIS}, []
        for seed in SEEDS:
            pv = np.concatenate([upper(pred_mats[(seed, roi)], pairs) for roi in ROIS])
            rc = corr(meas_vec, pv)
            seed_r.append(rc); seed_pred_isc.append(pv.mean())
            row = dict(model=m, seed=seed, r_cons=rc, predicted_isc_mean=float(pv.mean()),
                       accuracy_mean=float(np.mean([x["r_from_pred"] for x in acc if x["seed"] == seed and x["model"] == m])))
            for roi in ROIS:
                rr = corr(upper(meas_mats[roi], pairs), upper(pred_mats[(seed, roi)], pairs))
                seed_roi_r[roi].append(rr); row[f"r_{roi}"] = rr
            per_seed_rows.append(row)
        obs = float(np.mean(seed_r))

        # exact shared-node Mantel on mean-across-seeds statistic
        null = np.empty(len(node_perms))
        for k, perm in enumerate(node_perms):
            p = np.asarray(perm); ix = np.ix_(p, p)
            vals = []
            for seed in SEEDS:
                pv = np.concatenate([upper(pred_mats[(seed, roi)][ix], pairs) for roi in ROIS])
                vals.append(corr(meas_vec, pv))
            null[k] = np.mean(vals)
        p_mantel = float(np.sum(null >= obs - 1e-12) / len(null))

        # within-ROI pair-label permutation (same pair shuffle applied across seeds)
        seed_vecs = {(seed, roi): upper(pred_mats[(seed, roi)], pairs) for seed in SEEDS for roi in ROIS}
        nullp = np.empty(a.n_perm)
        for k in range(a.n_perm):
            orders = {roi: rng.permutation(len(pairs)) for roi in ROIS}
            nullp[k] = np.mean([corr(meas_vec, np.concatenate([seed_vecs[(seed, roi)][orders[roi]] for roi in ROIS]))
                                for seed in SEEDS])
        p_pair = float((1 + np.sum(nullp >= obs)) / (1 + a.n_perm))

        accs = [r["accuracy_mean"] for r in per_seed_rows if r["model"] == m]
        srow = dict(dataset=a.dataset, model=m, n_subsets=len(SEEDS), n_subjects=n,
                    r_cons_mean=obs, r_cons_sd=float(np.std(seed_r, ddof=1)),
                    r_cons_min=float(np.min(seed_r)), r_cons_max=float(np.max(seed_r)),
                    predicted_isc_mean=float(np.mean(seed_pred_isc)),
                    measured_isc_mean=float(meas_vec.mean()),
                    accuracy_mean_over_subsets=float(np.mean(accs)),
                    accuracy_min=float(np.min(accs)), accuracy_max=float(np.max(accs)),
                    p_mantel_exact_shared=p_mantel, n_node_perms=len(node_perms),
                    p_pair_label_perm=p_pair)
        for roi in ROIS:
            srow[f"r_{roi}_mean"] = float(np.mean(seed_roi_r[roi]))
        summary.append(srow)

    for name, rows in (("isc_subset_summary.csv", summary), ("isc_subset_per_seed.csv", per_seed_rows)):
        with (a.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(dataset=a.dataset, root=str(a.root), seeds=SEEDS,
                                                        rng_seed=a.seed, n_perm=a.n_perm), indent=2))
    for r in summary:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
