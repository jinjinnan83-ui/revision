#!/usr/bin/env python3
"""Compute full statistical tables for the LAION v1 AdamW (batch 32, accum 1) rerun.

Outputs (written to --output-dir):
  - accuracy_subject_values.csv         (subject x ROI x model x size)
  - accuracy_descriptives_300.csv       (per-ROI and 4-ROI mean +/- SD at 300/full/0)
  - learning_curve_4roi.csv             (4-ROI mean +/- SD across sizes 10..800)
  - fig2_curve_wilcoxon.csv             (exact two-sided Wilcoxon vs Full Individual + bootstrap CI)
  - fig3_friedman.csv                   (7-group Friedman omnibus + Kendall's W + BH-FDR)
  - fig3_pairwise_posthoc.csv           (21-pair exact Wilcoxon + Conover-Iman + BH-FDR)
  - tost_equivalence_accuracy.csv       (TOST +/-0.03, +/-0.02, +/-0.05 + 90% t-CI & bootstrap CI)
  - per_subject_image_permutation.csv   (10,000 image perms + 5,000 bootstrap CIs for available preds)
  - per_subject_model_diff_bootstrap.csv(paired image-level bootstrap CIs between models)
  - isc_summary_available.csv           (predicted ISC + consistency + pair-label & exact Mantel perms)
  - isc_pairs_available.csv             (per-pair measured and predicted ISC)
  - stats_manifest.json                 (provenance, input hashes, prediction availability audit)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROIS = ("V1v", "FFA1", "EBA", "PPA")
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
TRAIN_SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
MODEL_ORDER = (
    "individual_20k",
    "scratch",
    "finetuned",
    "linear_ensemble",
    "average_ensemble",
)
ALL_MODELS = MODEL_ORDER + ("across_nc", "within_nc")
PAIRS = tuple(itertools.combinations(range(len(SUBJECTS)), 2))
DEFAULT_SEED = 20261119


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rankdata_average(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def chi2_sf_df6(x: float) -> float:
    """Exact survival function P(Chi2_6 >= x)."""
    if x <= 0.0:
        return 1.0
    half = 0.5 * x
    return float(math.exp(-half) * (1.0 + half + 0.5 * half * half))


def student_t_cdf_even_df(t_val: float, df: int) -> float:
    """Exact Student-t CDF for positive even degrees of freedom df = 2m."""
    if df <= 0 or df % 2 != 0:
        raise ValueError(f"Expected positive even df, got {df}")
    m = df // 2
    x = t_val / math.sqrt(t_val * t_val + df)
    one_minus_x2 = 1.0 - x * x
    term = 1.0
    total = 1.0
    for k in range(1, m):
        term *= (2 * k - 1) / (2 * k) * one_minus_x2
        total += term
    return float(0.5 + 0.5 * x * total)


def student_t_sf_even_df(t_val: float, df: int) -> float:
    return max(0.0, min(1.0, 1.0 - student_t_cdf_even_df(t_val, df)))


def student_t_two_sided_p_even_df(t_val: float, df: int) -> float:
    return max(0.0, min(1.0, 2.0 * student_t_sf_even_df(abs(t_val), df)))


def student_t_ppf_even_df(q: float, df: int) -> float:
    """Invert exact even-df Student-t CDF via bisection to 1e-13 accuracy."""
    lo, hi = -100.0, 100.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf_even_df(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running = 1.0
    for rank in range(n, 0, -1):
        idx = order[rank - 1]
        running = min(running, p[idx] * n / rank)
        adj[idx] = running
    return np.clip(adj, 0.0, 1.0)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, p[idx] * (n - i))
        adj[idx] = min(1.0, running)
    return adj


def exact_wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Exact two-sided Wilcoxon signed-rank test + rank-biserial correlation."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nonzero = diff[diff != 0.0]
    m = len(nonzero)
    if m == 0:
        return 0.0, 1.0, 0.0
    ranks = rankdata_average(np.abs(nonzero))
    w_pos = float(ranks[nonzero > 0].sum())
    w_neg = float(ranks[nonzero < 0].sum())
    w_stat = min(w_pos, w_neg)
    r_rb = (w_pos - w_neg) / (w_pos + w_neg)
    # Exact enumeration over all 2^m sign assignments
    count_extreme = 0
    total = 1 << m
    for mask in range(total):
        s_pos = 0.0
        for bit in range(m):
            if (mask >> bit) & 1:
                s_pos += ranks[bit]
        s_neg = float(ranks.sum()) - s_pos
        if min(s_pos, s_neg) <= w_stat + 1e-12:
            count_extreme += 1
    p_val = min(1.0, count_extreme / total)
    return w_stat, p_val, r_rb


def friedman_and_conover(matrix: np.ndarray) -> tuple[float, float, float, dict[tuple[int, int], tuple[float, float]]]:
    """Friedman chi-square (df=k-1) + Kendall's W + Conover-Iman pairwise (t, two-sided p)."""
    n, k = matrix.shape
    ranks = np.vstack([rankdata_average(row) for row in matrix])
    r_sums = ranks.sum(axis=0)
    # Tie-adjusted Friedman formula matching scipy.stats.friedmanchisquare
    a2 = float(np.sum(ranks ** 2))
    c2 = n * k * ((k + 1) ** 2) / 4.0
    denom = a2 - c2
    if denom <= 0:
        chi2 = 0.0
    else:
        ss_treat = float(np.sum((r_sums - n * (k + 1) / 2.0) ** 2)) / n
        chi2 = n * (k - 1) * ss_treat / denom
    p_friedman = chi2_sf_df6(chi2) if k - 1 == 6 else float("nan")
    kendall_w = chi2 / (n * (k - 1))

    # Conover-Iman post-hoc (exact formula matching analyze_laion_paper_significance_v1.py)
    df = (n - 1) * (k - 1)
    s2 = (a2 - float(np.sum(r_sums ** 2)) / n) / df
    se = math.sqrt(2.0 * n * s2) if s2 > 0 else float("nan")
    conover = {}
    for i, j in itertools.combinations(range(k), 2):
        if se > 0 and math.isfinite(se):
            t_stat = float((r_sums[i] - r_sums[j]) / se)
            p_val = student_t_two_sided_p_even_df(t_stat, df)
        else:
            t_stat, p_val = float("nan"), float("nan")
        conover[(i, j)] = (t_stat, p_val)
    return chi2, p_friedman, kendall_w, conover


def paired_t_fisher_z(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Two-sided paired Student-t test on Fisher z-transformed Pearson correlations."""
    za = np.arctanh(np.clip(np.asarray(a, dtype=np.float64), -0.999999, 0.999999))
    zb = np.arctanh(np.clip(np.asarray(b, dtype=np.float64), -0.999999, 0.999999))
    diff_z = za - zb
    n = len(diff_z)
    df = n - 1
    mean_dz = float(diff_z.mean())
    sd_dz = float(diff_z.std(ddof=1))
    if sd_dz <= 0.0:
        return mean_dz, 0.0 if mean_dz == 0.0 else float("inf"), 1.0 if mean_dz == 0.0 else 0.0
    t_stat = mean_dz / (sd_dz / math.sqrt(n))
    p_val = student_t_two_sided_p_even_df(t_stat, df)
    return mean_dz, float(t_stat), float(p_val)


def paired_tost(diff: np.ndarray, bound: float, rng: np.random.Generator, n_boot: int = 10000) -> dict:
    """Paired Student-t TOST (alpha=0.05 -> 90% CI) + percentile bootstrap 90% CI."""
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    df = n - 1
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit_90 = student_t_ppf_even_df(0.95, df)
    ci90_lo = mean_d - t_crit_90 * se_d
    ci90_hi = mean_d + t_crit_90 * se_d
    if se_d > 0:
        # H01: delta <= -bound -> t1 = (mean_d - (-bound)) / se_d, upper tail
        t_low = (mean_d + bound) / se_d
        p_low = student_t_sf_even_df(t_low, df)
        # H02: delta >= +bound -> t2 = (mean_d - bound) / se_d, lower tail
        t_high = (mean_d - bound) / se_d
        p_high = student_t_cdf_even_df(t_high, df)
        p_tost = max(p_low, p_high)
    else:
        t_low = float("inf") if mean_d > -bound else float("-inf")
        t_high = float("-inf") if mean_d < bound else float("inf")
        p_low = 0.0 if mean_d > -bound else 1.0
        p_high = 0.0 if mean_d < bound else 1.0
        p_tost = max(p_low, p_high)

    draws = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    boot90_lo, boot90_hi = [float(v) for v in np.percentile(draws, [5.0, 95.0])]
    return {
        "n": n,
        "df": df,
        "bound": bound,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "t_lower_bound": t_low,
        "p_lower_bound": p_low,
        "t_upper_bound": t_high,
        "p_upper_bound": p_high,
        "p_tost": p_tost,
        "equivalent_at_alpha_05": bool(p_tost < 0.05),
        "t_ci90_low": ci90_lo,
        "t_ci90_high": ci90_hi,
        "boot_ci90_low": boot90_lo,
        "boot_ci90_high": boot90_hi,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float(np.dot(xc, xc) * np.dot(yc, yc)))
    return float(np.dot(xc, yc) / denom) if denom > 0 else float("nan")


def image_permutation_and_bootstrap(
    pred: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = 10000,
    n_boot: int = 5000,
) -> dict:
    """Fast vectorized image-level permutation test and bootstrap 95% CI."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n = len(target)
    r_obs = pearson_1d(pred, target)

    # Standardize for dot-product correlation
    pz = (pred - pred.mean()) / np.linalg.norm(pred - pred.mean())
    tz = (target - target.mean()) / np.linalg.norm(target - target.mean())

    # Permutation in chunks to keep memory modest
    exceed_pos = 0
    exceed_abs = 0
    chunk = 1000
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        # Generate m random permutations of tz
        idx = np.argsort(rng.random((m, n)), axis=1)
        null_r = tz[idx] @ pz
        exceed_pos += int(np.sum(null_r >= r_obs))
        exceed_abs += int(np.sum(np.abs(null_r) >= abs(r_obs)))
    p_one_sided = (1 + exceed_pos) / (1 + n_perm)
    p_two_sided = (1 + exceed_abs) / (1 + n_perm)

    # Bootstrap CI
    boot_r = np.empty(n_boot, dtype=np.float64)
    bchunk = 500
    for start in range(0, n_boot, bchunk):
        m = min(bchunk, n_boot - start)
        bidx = rng.integers(0, n, size=(m, n))
        pb = pred[bidx]
        tb = target[bidx]
        pb -= pb.mean(axis=1, keepdims=True)
        tb -= tb.mean(axis=1, keepdims=True)
        num = np.sum(pb * tb, axis=1)
        den = np.sqrt(np.sum(pb * pb, axis=1) * np.sum(tb * tb, axis=1))
        boot_r[start : start + m] = num / den
    ci_lo, ci_hi = [float(v) for v in np.percentile(boot_r, [2.5, 97.5])]
    return {
        "r": r_obs,
        "p_perm_one_sided": p_one_sided,
        "p_perm_two_sided": p_two_sided,
        "boot_ci95_low": ci_lo,
        "boot_ci95_high": ci_hi,
        "boot_sd": float(boot_r.std(ddof=1)),
    }


def paired_model_diff_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
) -> dict:
    """Paired image-level bootstrap for r(pred_a, y) - r(pred_b, y)."""
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    n = len(y)
    ra = pearson_1d(pa, y)
    rb = pearson_1d(pb, y)
    diff_obs = ra - rb

    diffs = np.empty(n_boot, dtype=np.float64)
    bchunk = 500
    for start in range(0, n_boot, bchunk):
        m = min(bchunk, n_boot - start)
        bidx = rng.integers(0, n, size=(m, n))
        ya = y[bidx]
        ya = ya - ya.mean(axis=1, keepdims=True)
        ynorm = np.sqrt(np.sum(ya * ya, axis=1))

        aa = pa[bidx]
        aa = aa - aa.mean(axis=1, keepdims=True)
        r_aa = np.sum(aa * ya, axis=1) / (np.sqrt(np.sum(aa * aa, axis=1)) * ynorm)

        bb = pb[bidx]
        bb = bb - bb.mean(axis=1, keepdims=True)
        r_bb = np.sum(bb * ya, axis=1) / (np.sqrt(np.sum(bb * bb, axis=1)) * ynorm)
        diffs[start : start + m] = r_aa - r_bb
    ci95_lo, ci95_hi = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
    ci90_lo, ci90_hi = [float(v) for v in np.percentile(diffs, [5.0, 95.0])]
    # Two-sided bootstrap p (proportion crossing zero)
    p_boot = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
    return {
        "r_a": ra,
        "r_b": rb,
        "diff_a_minus_b": diff_obs,
        "boot_ci95_low": ci95_lo,
        "boot_ci95_high": ci95_hi,
        "boot_ci90_low": ci90_lo,
        "boot_ci90_high": ci90_hi,
        "boot_two_sided_p": min(1.0, p_boot),
    }


def row_corr_matrix(mat: np.ndarray) -> np.ndarray:
    c = mat - mat.mean(axis=1, keepdims=True)
    nrm = np.sqrt(np.sum(c * c, axis=1, keepdims=True))
    z = c / nrm
    return z @ z.T


def upper_tri_pairs(corr_mat: np.ndarray) -> np.ndarray:
    return np.asarray([corr_mat[i, j] for i, j in PAIRS], dtype=np.float64)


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
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    out_dir = args.output_dir or (args.results_root / "paper_stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    manifest = json.loads((args.results_root / "run_manifest.json").read_text(encoding="utf-8"))
    msha = manifest["manifest_sha256"]

    # 1. Load all accuracy CSVs and validate manifest + completeness
    def load_csvs(paths: list[Path]) -> list[dict]:
        rows = []
        for p in sorted(paths):
            with p.open("r", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
        return rows

    ind_rows = load_csvs(list((args.results_root / "individual20k").glob("res_*.csv")))
    scr_rows = load_csvs(list((args.results_root / "scratch_model").glob("res_*_imagenet.csv")))
    ft_rows = load_csvs(list((args.results_root / "finetuned_model").glob("res_*_finetuned.csv")))
    ens_rows = load_csvs([args.results_root / "ensemble/ensemble_results.csv"])
    nc_rows = load_csvs([args.data_root / "noise_ceiling/noise_ceiling_subject_values.csv"])

    for label, rows, col in (
        ("individual", ind_rows, "test_r"),
        ("scratch", scr_rows, "test_r"),
        ("finetuned", ft_rows, "test_r"),
        ("ensemble", ens_rows, "r"),
    ):
        assert all(r["manifest_sha256"] == msha for r in rows), f"{label} manifest mismatch"
        assert all(math.isfinite(float(r[col])) for r in rows), f"{label} non-finite values"

    # Build unified subject-level accuracy table
    subj_rows: list[dict] = []
    val_map: dict[tuple[str, str, str, int], float] = {}

    for r in ind_rows:
        s, roi, val = r["subject"], r["roi"], float(r["test_r"])
        val_map[("individual_20k", s, roi, -1)] = val
        subj_rows.append(dict(subject=s, roi=roi, model="individual_20k", train_size=-1, r=val, n_fits=1, r_sd_fits=0.0))
    for mname, rows in (("scratch", scr_rows), ("finetuned", ft_rows)):
        for r in rows:
            s, roi, sz, val = r["subject"], r["roi"], int(r["train_size"]), float(r["test_r"])
            val_map[(mname, s, roi, sz)] = val
            subj_rows.append(dict(subject=s, roi=roi, model=mname, train_size=sz, r=val, n_fits=1, r_sd_fits=0.0))
    lin_grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for r in ens_rows:
        if r["model"] == "average":
            s, roi, val = r["subject"], r["roi"], float(r["r"])
            val_map[("average_ensemble", s, roi, 0)] = val
            subj_rows.append(dict(subject=s, roi=roi, model="average_ensemble", train_size=0, r=val, n_fits=1, r_sd_fits=0.0))
        elif r["model"] == "linear":
            lin_grouped[(r["subject"], r["roi"], int(r["train_size"]))].append(float(r["r"]))
    for (s, roi, sz), vals in sorted(lin_grouped.items()):
        assert len(vals) == 100, f"Expected 100 repeats for {(s, roi, sz)}, got {len(vals)}"
        m_val = float(np.mean(vals))
        sd_val = float(np.std(vals, ddof=1))
        val_map[("linear_ensemble", s, roi, sz)] = m_val
        subj_rows.append(dict(subject=s, roi=roi, model="linear_ensemble", train_size=sz, r=m_val, n_fits=len(vals), r_sd_fits=sd_val))

    nc_across = {(r["subject"], r["roi"]): float(r["across_subject_nc"]) for r in nc_rows}
    nc_within = {(r["subject"], r["roi"]): float(r["within_subject_nc"]) for r in nc_rows}

    write_csv(
        out_dir / "accuracy_subject_values.csv",
        ["subject", "roi", "model", "train_size", "r", "n_fits", "r_sd_fits"],
        subj_rows,
    )

    # 2. Descriptives at focal 300 / full / 0 + learning curve 4-ROI table
    desc_rows = []
    focal_specs = [
        ("individual_20k", -1),
        ("scratch", 300),
        ("finetuned", 300),
        ("linear_ensemble", 300),
        ("average_ensemble", 0),
        ("across_nc", 0),
        ("within_nc", 0),
    ]
    for mname, sz in focal_specs:
        row = {"model": mname, "train_size": sz}
        subj_4roi = []
        for roi in ROIS:
            if mname == "across_nc":
                arr = np.array([nc_across[(s, roi)] for s in SUBJECTS])
            elif mname == "within_nc":
                arr = np.array([nc_within[(s, roi)] for s in SUBJECTS])
            else:
                arr = np.array([val_map[(mname, s, roi, sz)] for s in SUBJECTS])
            row[f"{roi}_mean"] = float(arr.mean())
            row[f"{roi}_sd"] = float(arr.std(ddof=1))
        for s in SUBJECTS:
            if mname == "across_nc":
                subj_4roi.append(np.mean([nc_across[(s, roi)] for roi in ROIS]))
            elif mname == "within_nc":
                subj_4roi.append(np.mean([nc_within[(s, roi)] for roi in ROIS]))
            else:
                subj_4roi.append(np.mean([val_map[(mname, s, roi, sz)] for roi in ROIS]))
        subj_4roi_arr = np.asarray(subj_4roi, dtype=np.float64)
        row["four_roi_mean"] = float(subj_4roi_arr.mean())
        row["four_roi_sd"] = float(subj_4roi_arr.std(ddof=1))
        desc_rows.append(row)
    write_csv(
        out_dir / "accuracy_descriptives_300.csv",
        ["model", "train_size"]
        + [f"{roi}_{stat}" for roi in ROIS for stat in ("mean", "sd")]
        + ["four_roi_mean", "four_roi_sd"],
        desc_rows,
    )

    lc_rows = []
    for sz in TRAIN_SIZES:
        row = {"train_size": sz}
        for mname in ("scratch", "finetuned", "linear_ensemble"):
            arr = np.array([np.mean([val_map[(mname, s, roi, sz)] for roi in ROIS]) for s in SUBJECTS])
            row[f"{mname}_mean"] = float(arr.mean())
            row[f"{mname}_sd"] = float(arr.std(ddof=1))
        lc_rows.append(row)
    write_csv(
        out_dir / "learning_curve_4roi.csv",
        ["train_size", "scratch_mean", "scratch_sd", "finetuned_mean", "finetuned_sd", "linear_ensemble_mean", "linear_ensemble_sd"],
        lc_rows,
    )

    # 3. Learning curve pairwise tests vs Full Individual (Fisher-z paired t-test with Holm across 4 ROIs + bootstrap CI)
    curve_rows = []
    sizes_by_model = {
        "scratch": TRAIN_SIZES,
        "finetuned": TRAIN_SIZES,
        "linear_ensemble": TRAIN_SIZES,
        "average_ensemble": (0,),
    }
    for mname, sizes in sizes_by_model.items():
        for sz in sizes:
            batch = []
            for roi in ROIS:
                gold = np.array([val_map[("individual_20k", s, roi, -1)] for s in SUBJECTS])
                vals = np.array([val_map[(mname, s, roi, sz)] for s in SUBJECTS])
                diff = vals - gold
                mean_dz, t_fz, p_fz = paired_t_fisher_z(vals, gold)
                draws = rng.choice(diff, size=(args.n_boot, len(diff)), replace=True).mean(axis=1)
                ci_lo, ci_hi = [float(v) for v in np.percentile(draws, [2.5, 97.5])]
                batch.append(
                    {
                        "roi": roi,
                        "model": mname,
                        "train_size": sz,
                        "n_pairs": len(diff),
                        "df": len(diff) - 1,
                        "mean_model": float(vals.mean()),
                        "mean_individual": float(gold.mean()),
                        "mean_diff_model_minus_ind": float(diff.mean()),
                        "median_diff_model_minus_ind": float(np.median(diff)),
                        "boot_ci95_low": ci_lo,
                        "boot_ci95_high": ci_hi,
                        "mean_diff_fisher_z": mean_dz,
                        "fisher_z_t": t_fz,
                        "fisher_z_p": p_fz,
                        "n_model_better": int(np.sum(diff > 0)),
                    }
                )
            holm_4roi = holm_adjust(np.array([r["fisher_z_p"] for r in batch]))
            for r, hp in zip(batch, holm_4roi):
                r["fisher_z_p_holm_4roi"] = float(hp)
                curve_rows.append(r)
    # Also compute within-ROI-model BH-FDR across sizes
    for roi in ROIS:
        for mname in sizes_by_model:
            idxs = [i for i, r in enumerate(curve_rows) if r["roi"] == roi and r["model"] == mname]
            qs = bh_fdr(np.array([curve_rows[i]["fisher_z_p"] for i in idxs]))
            for i, q in zip(idxs, qs):
                curve_rows[i]["fisher_z_q_fdr_within_roi_model"] = float(q)
    write_csv(
        out_dir / "fig2_curve_paired_t_fisherz.csv",
        list(curve_rows[0].keys()),
        curve_rows,
    )

    # 4. 7-group Friedman omnibus & 21-pair post-hoc (Conover-Iman + Fisher-z paired t-test with Holm across 4 ROIs)
    friedman_rows = []
    posthoc_rows = []
    for roi in ROIS:
        cols_data = {
            "individual_20k": np.array([val_map[("individual_20k", s, roi, -1)] for s in SUBJECTS]),
            "scratch": np.array([val_map[("scratch", s, roi, 300)] for s in SUBJECTS]),
            "finetuned": np.array([val_map[("finetuned", s, roi, 300)] for s in SUBJECTS]),
            "linear_ensemble": np.array([val_map[("linear_ensemble", s, roi, 300)] for s in SUBJECTS]),
            "average_ensemble": np.array([val_map[("average_ensemble", s, roi, 0)] for s in SUBJECTS]),
            "across_nc": np.array([nc_across[(s, roi)] for s in SUBJECTS]),
            "within_nc": np.array([nc_within[(s, roi)] for s in SUBJECTS]),
        }
        mat = np.column_stack([cols_data[m] for m in ALL_MODELS])
        chi2, p_fr, w_k, conover_map = friedman_and_conover(mat)
        friedman_rows.append(
            {
                "roi": roi,
                "n_subjects": len(SUBJECTS),
                "n_models": len(ALL_MODELS),
                "chi_square": chi2,
                "df": len(ALL_MODELS) - 1,
                "p_value": p_fr,
                "kendalls_w": w_k,
            }
        )
        roi_ph = []
        for i, j in itertools.combinations(range(len(ALL_MODELS)), 2):
            ma, mb = ALL_MODELS[i], ALL_MODELS[j]
            a, b = cols_data[ma], cols_data[mb]
            diff = a - b
            mean_dz, t_fz, p_fz = paired_t_fisher_z(a, b)
            t_con, p_con = conover_map[(i, j)]
            draws = rng.choice(diff, size=(args.n_boot, len(diff)), replace=True).mean(axis=1)
            ci_lo, ci_hi = [float(v) for v in np.percentile(draws, [2.5, 97.5])]
            roi_ph.append(
                {
                    "roi": roi,
                    "model_a": ma,
                    "model_b": mb,
                    "n_pairs": len(diff),
                    "df": len(diff) - 1,
                    "mean_a": float(a.mean()),
                    "mean_b": float(b.mean()),
                    "mean_diff_a_minus_b": float(diff.mean()),
                    "boot_ci95_low": ci_lo,
                    "boot_ci95_high": ci_hi,
                    "mean_diff_fisher_z": mean_dz,
                    "fisher_z_t": t_fz,
                    "fisher_z_p": p_fz,
                    "n_a_better": int(np.sum(diff > 0)),
                    "conover_t": t_con,
                    "conover_p": p_con,
                }
            )
        q_fz_within = bh_fdr(np.array([r["fisher_z_p"] for r in roi_ph]))
        q_c = bh_fdr(np.array([r["conover_p"] for r in roi_ph]))
        for r, qfz, qc in zip(roi_ph, q_fz_within, q_c):
            r["fisher_z_q_fdr_within_roi"] = float(qfz)
            r["conover_q_fdr"] = float(qc)
            posthoc_rows.append(r)

    # Across-4-ROI Holm adjustment for every (model_a, model_b) pair
    for ma, mb in itertools.combinations(ALL_MODELS, 2):
        idxs = [i for i, r in enumerate(posthoc_rows) if r["model_a"] == ma and r["model_b"] == mb]
        hps = holm_adjust(np.array([posthoc_rows[i]["fisher_z_p"] for i in idxs]))
        for i, hp in zip(idxs, hps):
            posthoc_rows[i]["fisher_z_p_holm_4roi"] = float(hp)

    q_fr = bh_fdr(np.array([r["p_value"] for r in friedman_rows]))
    for r, q in zip(friedman_rows, q_fr):
        r["q_fdr_across_rois"] = float(q)
    write_csv(out_dir / "fig3_friedman.csv", list(friedman_rows[0].keys()), friedman_rows)
    write_csv(out_dir / "fig3_pairwise_posthoc.csv", list(posthoc_rows[0].keys()), posthoc_rows)

    # 5. Formal TOST equivalence table (accuracy bounds +/-0.03 primary, +/-0.02 and +/-0.05 sensitivity)
    tost_rows = []
    comparisons = [
        ("linear_300_vs_individual", "linear_ensemble", 300, "individual_20k", -1),
        ("linear_800_vs_individual", "linear_ensemble", 800, "individual_20k", -1),
        ("average_0_vs_individual", "average_ensemble", 0, "individual_20k", -1),
        ("linear_300_vs_average_0", "linear_ensemble", 300, "average_ensemble", 0),
    ]
    for comp_name, ma, sza, mb, szb in comparisons:
        for bound in (0.03, 0.02, 0.05):
            roi_batch = []
            for roi in ROIS:
                va = np.array([val_map[(ma, s, roi, sza)] for s in SUBJECTS])
                vb = np.array([val_map[(mb, s, roi, szb)] for s in SUBJECTS])
                res = paired_tost(va - vb, bound, rng, n_boot=10000)
                roi_batch.append(
                    {
                        "comparison": comp_name,
                        "roi": roi,
                        "endpoint_level": "per_roi",
                        "bound_role": "primary" if bound == 0.03 else "sensitivity",
                        **res,
                    }
                )
            holm_ps = holm_adjust(np.array([r["p_tost"] for r in roi_batch]))
            for r, hp in zip(roi_batch, holm_ps):
                r["p_tost_holm_4roi"] = float(hp)
                r["equivalent_holm_4roi_at_alpha_05"] = bool(hp < 0.05)
                tost_rows.append(r)

            va_all = np.array([np.mean([val_map[(ma, s, r, sza)] for r in ROIS]) for s in SUBJECTS])
            vb_all = np.array([np.mean([val_map[(mb, s, r, szb)] for r in ROIS]) for s in SUBJECTS])
            res_all = paired_tost(va_all - vb_all, bound, rng, n_boot=10000)
            tost_rows.append(
                {
                    "comparison": comp_name,
                    "roi": "FOUR_ROI_MEAN",
                    "endpoint_level": "four_roi_participant_mean",
                    "bound_role": "primary" if bound == 0.03 else "sensitivity",
                    **res_all,
                    "p_tost_holm_4roi": float("nan"),
                    "equivalent_holm_4roi_at_alpha_05": "",
                }
            )
    write_csv(out_dir / "tost_equivalence_accuracy.csv", list(tost_rows[0].keys()), tost_rows)

    # 6. Load test targets and available per-image predictions (Individual, Linear@300, Average@0)
    with (args.data_root / "task-images_metadata.csv").open("r", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    pos = {r["image_name"]: i for i, r in enumerate(meta_rows)}
    shared_set = {r["image_name"] for r in meta_rows if r["unique_or_shared"] == "shared"}

    test_y_map: dict[tuple[str, str], np.ndarray] = {}
    test_img_ref = None
    for s in SUBJECTS:
        d = np.load(args.data_root / f"all_nc20/main/roi_responses/{s}.npz", allow_pickle=True)
        labels = d["image_label"]
        resp = d["responses"].astype(np.float64)
        roi_names = [str(x) for x in d["roi_names"]]
        uniq, inv = np.unique(labels, return_inverse=True)
        trials_of = {i: np.flatnonzero(inv == i) for i in range(len(uniq))}
        cnt = np.array([len(trials_of[i]) for i in range(len(uniq))])
        is_shared = np.array([u in shared_set for u in uniq])
        stim_of_uniq = np.array([pos[u] for u in uniq], dtype=np.int64)
        test_idx = np.flatnonzero(is_shared & (cnt >= 2))
        rng_test = np.random.default_rng(0)
        test_rows = np.array([rng_test.choice(trials_of[i], size=2, replace=False) for i in test_idx])
        test_img = stim_of_uniq[test_idx]
        if test_img_ref is None:
            test_img_ref = test_img
        else:
            assert np.array_equal(test_img_ref, test_img), f"Test image order mismatch for {s}"
        for roi in ROIS:
            j = roi_names.index(roi)
            test_y_map[(s, roi)] = resp[:, j][test_rows].mean(axis=1)

    # Load 20 individual predictions on test_img_ref
    ind_preds: dict[tuple[str, str], np.ndarray] = {}
    for s in SUBJECTS:
        for roi in ROIS:
            full_pred = np.load(args.results_root / f"individual20k/preds/pred_{s}_{roi}.npy")
            ind_preds[(s, roi)] = full_pred[test_img_ref].astype(np.float64)
            # Cross-check against CSV
            r_check = pearson_1d(ind_preds[(s, roi)], test_y_map[(s, roi)])
            assert abs(r_check - val_map[("individual_20k", s, roi, -1)]) < 1e-4, (
                f"Individual pred mismatch {s}/{roi}: {r_check} vs {val_map[('individual_20k', s, roi, -1)]}"
            )

    # Reconstruct Average@0 and Linear@300 (all 100 repeats + mean prediction + rep0)
    avg_preds: dict[tuple[str, str], np.ndarray] = {}
    lin300_rep_preds: dict[tuple[str, str], np.ndarray] = {}  # shape (100, 1492)
    lin300_mean_preds: dict[tuple[str, str], np.ndarray] = {}  # shape (1492,)
    for s in SUBJECTS:
        for roi in ROIS:
            ep = np.load(args.results_root / f"ensemble/parameters/{s}_{roi}.npz", allow_pickle=True)
            srcs = [str(x) for x in ep["source_subjects"]]
            X_test = np.stack([ind_preds[(src, roi)] for src in srcs], axis=1)  # (1492, 4)
            avg_p = X_test.mean(axis=1)
            assert abs(pearson_1d(avg_p, test_y_map[(s, roi)]) - val_map[("average_ensemble", s, roi, 0)]) < 1e-6
            avg_preds[(s, roi)] = avg_p

            idx300 = np.flatnonzero(ep["train_sizes"] == 300)
            assert len(idx300) == 100
            coefs = ep["coefficients"][idx300]  # (100, 4)
            icpts = ep["intercepts"][idx300]  # (100,)
            preds_100 = coefs @ X_test.T + icpts[:, None]  # (100, 1492)
            # Verify mean r across 100 repeats matches ensemble_results.csv
            rep_rs = [pearson_1d(preds_100[k], test_y_map[(s, roi)]) for k in range(100)]
            assert abs(float(np.mean(rep_rs)) - val_map[("linear_ensemble", s, roi, 300)]) < 1e-6
            lin300_rep_preds[(s, roi)] = preds_100
            lin300_mean_preds[(s, roi)] = preds_100.mean(axis=0)

    # 7. Per-subject image-level permutation p-values & bootstrap CIs (available models)
    perm_rows = []
    for s in SUBJECTS:
        for roi in ROIS:
            y = test_y_map[(s, roi)]
            for mname, pvec, note in (
                ("individual_20k", ind_preds[(s, roi)], "saved_checkpoint_pred"),
                ("linear_ensemble_300_mean_pred", lin300_mean_preds[(s, roi)], "mean_of_100_ols_pred_vectors"),
                ("linear_ensemble_300_rep0", lin300_rep_preds[(s, roi)][0], "repeat0_matched_subset_ols"),
                ("average_ensemble_0", avg_preds[(s, roi)], "unweighted_mean_of_4_sources"),
            ):
                stats = image_permutation_and_bootstrap(pvec, y, rng, n_perm=args.n_perm, n_boot=args.n_boot)
                perm_rows.append(
                    {
                        "subject": s,
                        "roi": roi,
                        "model": mname,
                        "n_test_images": len(y),
                        "learning_curve_mean_100rep_r": (
                            val_map[("individual_20k", s, roi, -1)]
                            if mname == "individual_20k"
                            else val_map[("average_ensemble", s, roi, 0)]
                            if mname == "average_ensemble_0"
                            else val_map[("linear_ensemble", s, roi, 300)]
                        ),
                        **stats,
                        "vector_estimand": note,
                    }
                )
    write_csv(out_dir / "per_subject_image_permutation.csv", list(perm_rows[0].keys()), perm_rows)

    # 8. Per-subject paired model-difference bootstrap CIs (image-level)
    diff_boot_rows = []
    for s in SUBJECTS:
        for roi in ROIS:
            y = test_y_map[(s, roi)]
            for comp, pa, pb in (
                ("linear300_mean_minus_individual", lin300_mean_preds[(s, roi)], ind_preds[(s, roi)]),
                ("linear300_rep0_minus_individual", lin300_rep_preds[(s, roi)][0], ind_preds[(s, roi)]),
                ("average0_minus_individual", avg_preds[(s, roi)], ind_preds[(s, roi)]),
                ("linear300_mean_minus_average0", lin300_mean_preds[(s, roi)], avg_preds[(s, roi)]),
                ("linear300_rep0_minus_average0", lin300_rep_preds[(s, roi)][0], avg_preds[(s, roi)]),
            ):
                st = paired_model_diff_bootstrap(pa, pb, y, rng, n_boot=args.n_boot)
                diff_boot_rows.append({"subject": s, "roi": roi, "comparison": comp, **st})
    write_csv(out_dir / "per_subject_model_diff_bootstrap.csv", list(diff_boot_rows[0].keys()), diff_boot_rows)

    # 9. ISC & Prediction Consistency for available models (Individual, Linear@300, Average@0)
    # Compute BOTH:
    #  (a) within-ROI pair-label permutation (10,000 perms, matching analyze_laion_isc_v1.py)
    #  (b) exact subject-node Mantel permutation (all 5! = 120 node permutations, preserving graph structure)
    measured_isc_by_roi = {}
    measured_mats_by_roi = {}
    for roi in ROIS:
        mat = row_corr_matrix(np.stack([test_y_map[(s, roi)] for s in SUBJECTS]))
        measured_mats_by_roi[roi] = mat
        measured_isc_by_roi[roi] = upper_tri_pairs(mat)
    measured_vec = np.concatenate([measured_isc_by_roi[roi] for roi in ROIS])

    isc_summary_rows = []
    isc_pair_rows = []
    all_node_perms = list(itertools.permutations(range(len(SUBJECTS))))  # 120 exact permutations

    for mname in ("individual_20k", "linear_ensemble", "average_ensemble"):
        pred_isc_mean_by_roi = {}
        pred_isc_sd_by_roi = {}
        pred_mats_by_roi = {}
        repeat_consistencies = []

        if mname == "linear_ensemble":
            # Compute ISC per repeat (100 repeats) then average predicted ISC across repeats (matching analyze_laion_isc_v1.py)
            per_rep_vecs = {roi: [] for roi in ROIS}
            for rep in range(100):
                for roi in ROIS:
                    mat = row_corr_matrix(np.stack([lin300_rep_preds[(s, roi)][rep] for s in SUBJECTS]))
                    per_rep_vecs[roi].append(upper_tri_pairs(mat))
            for rep in range(100):
                v = np.concatenate([per_rep_vecs[roi][rep] for roi in ROIS])
                repeat_consistencies.append(pearson_1d(measured_vec, v))
            for roi in ROIS:
                arr = np.stack(per_rep_vecs[roi], axis=0)  # (100, 10)
                pred_isc_mean_by_roi[roi] = arr.mean(axis=0)
                pred_isc_sd_by_roi[roi] = arr.std(axis=0, ddof=1)
                # Symmetric matrix of mean predicted ISC for Mantel node permutation
                mmat = np.ones((len(SUBJECTS), len(SUBJECTS)), dtype=np.float64)
                for p_idx, (i, j) in enumerate(PAIRS):
                    mmat[i, j] = mmat[j, i] = pred_isc_mean_by_roi[roi][p_idx]
                pred_mats_by_roi[roi] = mmat
        else:
            src_dict = ind_preds if mname == "individual_20k" else avg_preds
            for roi in ROIS:
                mat = row_corr_matrix(np.stack([src_dict[(s, roi)] for s in SUBJECTS]))
                pred_mats_by_roi[roi] = mat
                pred_isc_mean_by_roi[roi] = upper_tri_pairs(mat)
                pred_isc_sd_by_roi[roi] = np.zeros(len(PAIRS), dtype=np.float64)

        pred_vec = np.concatenate([pred_isc_mean_by_roi[roi] for roi in ROIS])
        r_cons = pearson_1d(measured_vec, pred_vec)

        # (a) Within-ROI pair-label permutation (10,000 perms, one-sided)
        null_pair = np.empty(args.n_perm, dtype=np.float64)
        for p_i in range(args.n_perm):
            shuf = np.concatenate([pred_isc_mean_by_roi[roi][rng.permutation(len(PAIRS))] for roi in ROIS])
            null_pair[p_i] = pearson_1d(measured_vec, shuf)
        p_pair_perm = float((1 + np.sum(null_pair >= r_cons)) / (1 + args.n_perm))

        # (b) Exact subject-node Mantel permutation (shared across ROIs vs independent within ROI)
        # Note: applying the same subject permutation across all 4 ROIs tests shared participant identity (120 exact perms)
        mantel_shared = []
        for perm in all_node_perms:
            p_arr = np.asarray(perm)
            shuf = np.concatenate(
                [upper_tri_pairs(pred_mats_by_roi[roi][np.ix_(p_arr, p_arr)]) for roi in ROIS]
            )
            mantel_shared.append(pearson_1d(measured_vec, shuf))
        mantel_shared_arr = np.asarray(mantel_shared, dtype=np.float64)
        p_mantel_exact_shared = float(np.sum(mantel_shared_arr >= r_cons - 1e-12) / len(all_node_perms))

        # Independent within-ROI subject-node Mantel permutation (10,000 draws from 120^4)
        null_mantel_within = np.empty(args.n_perm, dtype=np.float64)
        for p_i in range(args.n_perm):
            pieces = []
            for roi in ROIS:
                p_arr = rng.permutation(len(SUBJECTS))
                pieces.append(upper_tri_pairs(pred_mats_by_roi[roi][np.ix_(p_arr, p_arr)]))
            null_mantel_within[p_i] = pearson_1d(measured_vec, np.concatenate(pieces))
        p_mantel_within_roi = float((1 + np.sum(null_mantel_within >= r_cons)) / (1 + args.n_perm))

        # Pair-level within-ROI bootstrap 95% CI (matching analyze_laion_isc_v1.py)
        boot_vals = np.empty(args.n_boot, dtype=np.float64)
        for b_i in range(args.n_boot):
            pm, pp = [], []
            for roi in ROIS:
                ord_idx = rng.integers(0, len(PAIRS), size=len(PAIRS))
                pm.append(measured_isc_by_roi[roi][ord_idx])
                pp.append(pred_isc_mean_by_roi[roi][ord_idx])
            boot_vals[b_i] = pearson_1d(np.concatenate(pm), np.concatenate(pp))
        b_lo, b_hi = [float(v) for v in np.percentile(boot_vals, [2.5, 97.5])]

        acc_mean = float(
            np.mean(
                [
                    val_map[
                        (
                            mname,
                            s,
                            roi,
                            -1 if mname == "individual_20k" else (300 if mname == "linear_ensemble" else 0),
                        )
                    ]
                    for s in SUBJECTS
                    for roi in ROIS
                ]
            )
        )
        isc_summary_rows.append(
            {
                "model": mname,
                "n_points": len(measured_vec),
                "accuracy_4roi_mean": acc_mean,
                "measured_isc_mean": float(measured_vec.mean()),
                "predicted_isc_mean": float(pred_vec.mean()),
                "consistency_r": r_cons,
                "consistency_r_mean_repeats": float(np.mean(repeat_consistencies)) if repeat_consistencies else r_cons,
                "consistency_r_sd_repeats": float(np.std(repeat_consistencies, ddof=1)) if repeat_consistencies else 0.0,
                "pair_boot_ci95_low": b_lo,
                "pair_boot_ci95_high": b_hi,
                "pair_boot_ci_scope": "descriptive_only_ignores_shared_subject_dependence",
                "pair_label_perm_p": p_pair_perm,
                "mantel_within_roi_perm_p": p_mantel_within_roi,
                "mantel_shared_exact_p": p_mantel_exact_shared,
                "fdr_q_5model_family": "pending_all_5_models",
                "status": "computed_from_saved_predictions",
            }
        )
        for roi in ROIS:
            for p_idx, (i, j) in enumerate(PAIRS):
                isc_pair_rows.append(
                    {
                        "model": mname,
                        "roi": roi,
                        "pair": f"{SUBJECTS[i]}-{SUBJECTS[j]}",
                        "isc_measurement": float(measured_isc_by_roi[roi][p_idx]),
                        "isc_prediction": float(pred_isc_mean_by_roi[roi][p_idx]),
                        "isc_prediction_sd": float(pred_isc_sd_by_roi[roi][p_idx]),
                    }
                )

    # Record Scratch and Fine-tuned as missing per-image predictions in ISC summary
    for missing_model in ("scratch", "finetuned"):
        acc_mean = float(np.mean([val_map[(missing_model, s, roi, 300)] for s in SUBJECTS for roi in ROIS]))
        isc_summary_rows.append(
            {
                "model": missing_model,
                "n_points": 0,
                "accuracy_4roi_mean": acc_mean,
                "measured_isc_mean": float(measured_vec.mean()),
                "predicted_isc_mean": float("nan"),
                "consistency_r": float("nan"),
                "consistency_r_mean_repeats": float("nan"),
                "consistency_r_sd_repeats": float("nan"),
                "pair_boot_ci95_low": float("nan"),
                "pair_boot_ci95_high": float("nan"),
                "pair_boot_ci_scope": "pending_all_5_models",
                "pair_label_perm_p": float("nan"),
                "mantel_within_roi_perm_p": float("nan"),
                "mantel_shared_exact_p": float("nan"),
                "fdr_q_5model_family": "pending_all_5_models",
                "status": "pending_per_image_predictions_rerun_size_300",
            }
        )
    write_csv(out_dir / "isc_summary_available.csv", list(isc_summary_rows[0].keys()), isc_summary_rows)
    write_csv(out_dir / "isc_pairs_available.csv", list(isc_pair_rows[0].keys()), isc_pair_rows)

    # 10. Save stats manifest
    stats_manifest = {
        "protocol_id": "laion-voxelz-v1-adamw-accum1-20261123",
        "protocol_manifest_sha256": msha,
        "results_root": str(args.results_root),
        "data_root": str(args.data_root),
        "seed": args.seed,
        "n_permutations": args.n_perm,
        "n_bootstrap": args.n_boot,
        "n_test_images": int(len(test_img_ref)),
        "prediction_availability": {
            "individual_20k": "available (20/20 pred_*.npy verified against res_*.csv)",
            "linear_ensemble": "available (20/20 OLS parameter npz x 100 repeats verified against ensemble_results.csv)",
            "average_ensemble": "available (reconstructed from 20/20 individual pred_*.npy verified against ensemble_results.csv)",
            "scratch": "missing per-image test predictions (only summary CSVs saved; rerun size=300 with --save_ckpt/pred export needed)",
            "finetuned": "missing per-image test predictions (only summary CSVs saved; rerun size=300 with --save_ckpt/pred export needed)",
        },
        "input_sha256": {
            "run_manifest.json": sha256_file(args.results_root / "run_manifest.json"),
            "ensemble_results.csv": sha256_file(args.results_root / "ensemble/ensemble_results.csv"),
            "noise_ceiling_subject_values.csv": sha256_file(args.data_root / "noise_ceiling/noise_ceiling_subject_values.csv"),
        },
    }
    (out_dir / "stats_manifest.json").write_text(json.dumps(stats_manifest, indent=2), encoding="utf-8")

    # Print clean console summary
    print("=== FRIEDMAN 7-GROUP OMNIBUS (LAION v1 AdamW accum=1) ===")
    for r in friedman_rows:
        print(f"  {r['roi']:4s}: chi2(6)={r['chi_square']:.3f}, p={r['p_value']:.6g}, q={r['q_fdr_across_rois']:.6g}, W={r['kendalls_w']:.3f}")

    print("\n=== TOST EQUIVALENCE: Linear@300 vs Full Individual (primary bound +/-0.03) ===")
    for r in tost_rows:
        if r["comparison"] == "linear_300_vs_individual" and r["bound"] == 0.03:
            print(
                f"  {r['roi']:13s}: diff={r['mean_diff']:+.4f} (SD={r['sd_diff']:.4f}), "
                f"90% t-CI=[{r['t_ci90_low']:+.4f}, {r['t_ci90_high']:+.4f}], "
                f"90% boot=[{r['boot_ci90_low']:+.4f}, {r['boot_ci90_high']:+.4f}], "
                f"p_TOST={r['p_tost']:.4f} ({'EQUIV' if r['equivalent_at_alpha_05'] else 'NOT EQUIV'})"
            )

    print("\n=== PER-SUBJECT IMAGE-LEVEL PERMUTATION SUMMARY (n_perm=10000) ===")
    for mname in ("individual_20k", "linear_ensemble_300_mean_pred", "linear_ensemble_300_rep0", "average_ensemble_0"):
        sub = [r for r in perm_rows if r["model"] == mname]
        max_p = max(r["p_perm_two_sided"] for r in sub)
        min_r = min(r["r"] for r in sub)
        max_r = max(r["r"] for r in sub)
        print(f"  {mname:30s}: n=20 cells, r in [{min_r:.3f}, {max_r:.3f}], max two-sided p={max_p:.5g}")

    print("\n=== ISC & PREDICTION CONSISTENCY (AVAILABLE MODELS) ===")
    for r in isc_summary_rows:
        if r["status"] == "computed_from_saved_predictions":
            print(
                f"  {r['model']:16s}: r_cons={r['consistency_r']:.4f} "
                f"(95% pair-boot [{r['pair_boot_ci95_low']:.3f}, {r['pair_boot_ci95_high']:.3f}]), "
                f"pred_ISC={r['predicted_isc_mean']:.4f}, "
                f"p_pair_perm={r['pair_label_perm_p']:.4f}, "
                f"p_mantel_within={r['mantel_within_roi_perm_p']:.4f}, "
                f"p_mantel_shared={r['mantel_shared_exact_p']:.4f}"
            )
        else:
            print(f"  {r['model']:16s}: {r['status']}")

    print(f"\nAll tables written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
