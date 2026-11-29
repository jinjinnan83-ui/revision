"""Compute the report's image-level and single-fit ISC inference tables."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from assemble_adamw_report_figures import INPUT, OUT, ROOT, holm
from compute_isc_subset_robustness import ROIS, SEEDS, corr, load_laion, load_nsd
from compute_laion_adamw_accum1_stats import image_permutation_and_bootstrap, paired_model_diff_bootstrap
from plot_linear_ensemble_robustness_300 import laion_test_data

DEST = OUT.parent / "final_report_statistics"


def image_statistics():
    rng = np.random.default_rng(20261125)
    tests, contrasts = [], []
    for dataset in ("NSD", "LAION"):
        if dataset == "NSD":
            subjects, targets, deep, _ = load_nsd(ROOT / "results/nsd_individual20k_adamw_accum1_20261123/robustness_300")
        else:
            subjects, targets, deep, _ = load_laion(INPUT / "laion_robustness", ROOT / "data/laion_voxelz_v1_main")
            benchmark_targets, individual = laion_test_data(subjects)
        for roi in ROIS:
            if dataset == "NSD":
                fixed = np.stack([np.load(INPUT / f"nsd_average/{s}_{roi}/average.npz")["pred"].astype(float) for s in subjects])
                recovered = fixed.sum(axis=0) - 7 * fixed
            for idx, subject in enumerate(subjects):
                y = targets[subject, roi]
                if dataset == "NSD":
                    with np.load(INPUT / f"nsd_linear_300/{subject}_{roi}/size300.npz") as fit:
                        np.testing.assert_allclose(y, fit["test_true"])
                        linear = fit["pred"][0]
                    full, average = recovered[idx], fixed[idx]
                else:
                    np.testing.assert_allclose(y, benchmark_targets[subject, roi])
                    with np.load(INPUT / f"laion_linear/{subject}_{roi}.npz", allow_pickle=True) as fit:
                        k = np.flatnonzero(fit["train_sizes"] == 300)[0]
                        source = np.stack([individual[str(s), roi] for s in fit["source_subjects"]])
                        linear = fit["coefficients"][k] @ source + fit["intercepts"][k]
                    full, average = individual[subject, roi], source.mean(axis=0)
                vectors = {"individual": full, "average": average, "linear_repeat0": linear,
                           **{m: deep[SEEDS[0], m, subject, roi] for m in ("scratch","finetuned")}}
                for model, pred in vectors.items():
                    tests.append(dict(dataset=dataset, subject=subject, roi=roi, model=model, n_images=len(y),
                                      **image_permutation_and_bootstrap(pred, y, rng)))
                    if model != "individual":
                        contrasts.append(dict(dataset=dataset, subject=subject, roi=roi,
                                              comparison=f"{model}_minus_individual",
                                              **paired_model_diff_bootstrap(pred, full, y, rng)))
                contrasts.append(dict(dataset=dataset, subject=subject, roi=roi, comparison="finetuned_minus_scratch",
                                      **paired_model_diff_bootstrap(vectors["finetuned"], vectors["scratch"], y, rng)))
    frame = pd.DataFrame(tests)
    frame["p_holm_four_roi"] = frame.groupby(["dataset", "subject", "model"]).p_perm_two_sided.transform(holm)
    frame.to_csv(DEST / "per_subject_image_inference.csv", index=False)
    pd.DataFrame(contrasts).to_csv(DEST / "paired_image_bootstrap.csv", index=False)


def isc_statistics():
    data = pd.read_csv(OUT / "figure4_single_fit_panel_isc_pairs.csv")
    rows, equivalence = [], []
    for dataset, group in data.groupby("dataset"):
        subjects = (list(map(lambda a: f"S{a}", range(1, 9))) if dataset == "NSD"
                    else ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"])
        n = len(subjects)
        i, j = np.triu_indices(n, 1)
        fit_order = [f"{subjects[a]}-{subjects[b]}" for a,b in zip(i,j)]
        idx = pd.MultiIndex.from_product([ROIS, fit_order], names=["roi", "pair"])
        perm = np.array(list(permutations(range(n))))
        test = {}
        for model, g in group.groupby("model"):
            frame = g.set_index(["roi", "pair"]).reindex(idx)
            x = frame.isc_measurement.to_numpy()
            y = frame.isc_prediction.to_numpy()
            assert np.isfinite(np.r_[x, y]).all()
            r = corr(x,y)
            m = np.zeros((4,n,n))
            m[:,i,j] = m[:,j,i] = y.reshape(4,-1)
            values = m[:,perm[:,i],perm[:,j]].transpose(1,0,2).reshape(len(perm), -1)
            values -= values.mean(axis=1,keepdims=True)
            xc = x-x.mean()
            null = (values @ xc)/(np.linalg.norm(xc)*np.linalg.norm(values,axis=1))
            rows.append(dict(dataset=dataset, model=model, consistency_r=r, predicted_isc_mean=y.mean(),
                             n_subjects=n, n_exact_permutations=len(perm), p_one_sided=np.mean(null >= r-1e-12)))
            test[model] = (x,y,r)
        x, ref, r0 = test["individual_20k"]
        for model, (xx, yy, r) in test.items():
            np.testing.assert_allclose(x,xx)
            if model == "individual_20k":
                continue
            delta = r-r0
            loo = []
            for k in range(n):
                mask = np.tile((i != k) & (j != k), 4)
                loo.append(corr(x[mask],yy[mask])-corr(x[mask],ref[mask]))
            pseudo = n*delta-(n-1)*np.array(loo)
            se = pseudo.std(ddof=1)/np.sqrt(n)
            band = t.ppf(.95,n-1)*se
            bound = .10
            p_tost = max(t.sf((delta+bound)/se,n-1),t.cdf((delta-bound)/se,n-1))
            equivalence.append(dict(dataset=dataset, model=model, reference="individual_20k", n_subjects=n,
                                    delta_r=delta, jackknife_se=se, bound=bound, ci90_low=delta-band,
                                    ci90_high=delta+band, p_tost=p_tost, equivalent=p_tost<.05,
                                    method="delete-one-subject jackknife t approximation"))
    frame = pd.DataFrame(rows)
    frame["p_bonferroni_four_models"] = frame.p_one_sided.mul(4).clip(upper=1)
    frame.to_csv(DEST / "isc_single_fit_permutation.csv", index=False)
    pd.DataFrame(equivalence).to_csv(DEST / "isc_equivalence.csv", index=False)


def main():
    DEST.mkdir(exist_ok=True)
    isc_statistics()
    image_statistics()


if __name__ == "__main__":
    main()
