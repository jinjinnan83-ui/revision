"""Summarize transfer accuracy, 300-pair calibration variability and ISC."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output/adamw_accum1_results"
FITS = ROOT / "results/nsd_individual20k_adamw_accum1_20261123/nsd_to_laion_transfer/fits"
ROIS = ["V1v", "FFA1", "EBA", "PPA"]


def main():
    accuracy = pd.read_csv(OUT / "nsd_to_laion_subject_accuracy.csv")
    accuracy = accuracy[accuracy.train_size.isin([0, 300])]
    subjects = sorted(accuracy.subject.unique())
    assert len(subjects) == 5 and len(accuracy) == 40
    i, j = np.triu_indices(len(subjects), 1)
    measured, linear, average, scores = [], [], [], []
    image_order = None
    for roi in ROIS:
        targets, weights, fixed = [], [], []
        for subject in subjects:
            truth = accuracy.query("subject == @subject and roi == @roi").set_index("train_size")
            with np.load(FITS / f"{subject}_{roi}_linear_300.npz") as fit:
                images, target, pred = fit["test_img"], fit["test_true"], fit["pred"]
                assert pred.shape == (100, 1492)
                np.testing.assert_array_equal(fit["source_subjects"], np.arange(1, 9))
                if image_order is None:
                    image_order = images
                np.testing.assert_array_equal(images, image_order)
                r = np.corrcoef(np.vstack([pred, target]))[:-1, -1]
                np.testing.assert_allclose(r, fit["acc"], atol=1e-6)
                np.testing.assert_allclose([r.mean(), r.std(ddof=1)], truth.loc[300, ["r", "r_sd_fits"]].to_numpy(float), atol=1e-6)
                scores.append((subject, roi, r.mean(), r.std(ddof=1), r.min(), r.max(), *np.quantile(r, [.25,.75])))
            with np.load(FITS / f"{subject}_{roi}_average.npz") as fit:
                np.testing.assert_array_equal(fit["test_img"], image_order)
                np.testing.assert_array_equal(fit["test_true"], target)
                np.testing.assert_array_equal(fit["source_subjects"], np.arange(1, 9))
                np.testing.assert_allclose(np.corrcoef(fit["pred"], target)[0,1], truth.loc[0, "r"], atol=1e-6)
                fixed.append(fit["pred"])
            targets.append(target)
            weights.append(pred)
        measured.append(np.corrcoef(targets))
        linear.append(np.stack([np.corrcoef(p) for p in np.stack(weights, axis=1)]))
        average.append(np.corrcoef(fixed))

    measured = np.array(measured)[:, i, j].ravel()
    linear = np.array(linear).transpose(1, 0, 2, 3)
    linear_mean = linear.mean(axis=0)
    average = np.array(average)[:, i, j].ravel()
    assert np.allclose(average, 1, atol=1e-6)
    predicted = linear_mean[:, i, j].ravel()
    observed = np.corrcoef(measured, predicted)[0,1]
    null = [np.corrcoef(measured, linear_mean[:, p[i], p[j]].ravel())[0,1]
            for p in map(np.array, permutations(range(len(subjects))))]
    per_repeat = np.array([np.corrcoef(measured, m[:, i, j].ravel())[0,1] for m in linear])
    exact_p = np.mean(np.abs(null) >= abs(observed) - 1e-12)
    dest = OUT / "nsd_to_laion_300_analysis"
    dest.mkdir(exist_ok=True)
    stability = pd.DataFrame(scores, columns=["subject", "roi", "mean_r", "sd_r", "min_r", "max_r", "q25_r", "q75_r"])
    stability.to_csv(dest / "calibration_robustness_300.csv", index=False)
    pivot = accuracy.groupby(["model", "roi"]).r.mean().unstack()[ROIS]
    pivot["four_roi_mean"] = pivot.mean(axis=1)
    pivot.to_csv(dest / "accuracy_summary.csv")
    pd.DataFrame({
        "roi": np.repeat(ROIS, len(i)), "subject_a": np.tile(np.array(subjects)[i], 4),
        "subject_b": np.tile(np.array(subjects)[j], 4), "measured_isc": measured,
        "linear_isc": predicted, "average_isc": average,
    }).to_csv(dest / "isc_pairs.csv", index=False)
    pd.DataFrame([dict(model="linear_nsd_sources", n_subjects=5, n_roi_pair_points=40, consistency_r=observed,
                       p_exact_subject_two_sided=exact_p, repeat_r_mean=per_repeat.mean(), repeat_r_sd=per_repeat.std(ddof=1)),
                  dict(model="average_nsd_sources", n_subjects=5, n_roi_pair_points=40)]).to_csv(dest / "isc_summary.csv", index=False)
    print(pivot.to_string())
    print(stability.groupby("roi").sd_r.mean())
    print(f"Measurement ISC {measured.mean():.6f}; Linear ISC {predicted.mean():.6f}; Average ISC {average.mean():.6f}")
    print(f"Linear consistency {observed:.6f}; exact p {exact_p:.6f}; repeat mean {per_repeat.mean():.6f}; SD {per_repeat.std(ddof=1):.6f}")


if __name__ == "__main__":
    main()
