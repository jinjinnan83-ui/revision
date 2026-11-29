"""Compute one ISC consistency coefficient per saved 300-pair fit."""

import pandas as pd

from compute_isc_subset_robustness import SEEDS, corr, load_laion, load_nsd
from plot_isc_five_models import INPUT, OUT, ROOT, vectors


def main():
    nsd_root = ROOT / "results/nsd_individual20k_adamw_accum1_20261123/robustness_300"
    datasets = {
        "NSD": load_nsd(nsd_root),
        "LAION": load_laion(INPUT / "laion_robustness", ROOT / "data/laion_voxelz_v1_main"),
    }
    rows = []
    for dataset, (subjects, measured, predictions, _) in datasets.items():
        for model in ("scratch", "finetuned"):
            # Each vector contains the upper triangle of the subject-by-subject
            # ISC matrix for each ROI, concatenated in the same order.
            measured_isc, predicted_fits = vectors(subjects, measured, predictions, model)
            for seed, predicted_isc in zip(SEEDS, predicted_fits, strict=True):
                rows.append((dataset, model, seed, corr(measured_isc, predicted_isc)))
    results = pd.DataFrame(rows, columns=["dataset", "model", "subset_seed", "single_fit_consistency_r"])
    results.to_csv(OUT / "figure4_single_fit_isc.csv", index=False)
    print(results.pivot(index="subset_seed", columns=["dataset", "model"],
                        values="single_fit_consistency_r").round(4))


if __name__ == "__main__":
    main()
