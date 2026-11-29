"""Compare natural and OOD accuracy using saved 300-pair transfer fits."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("V1v", "FFA1", "EBA", "PPA")
N_DRAWS = 500
SEED = 20261124


def fit_correlations(predictions, target):
    centered_target = target - target.mean()
    centered_predictions = predictions - predictions.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(centered_predictions, axis=1) * np.linalg.norm(centered_target)
    if np.any(denominator == 0):
        raise ValueError("Constant predicted or measured response within a stimulus group")
    return centered_predictions @ centered_target / denominator


def summarize(differences):
    values = np.asarray(differences, dtype=float)
    effect = values.mean()
    signs = np.asarray(list(itertools.product((-1, 1), repeat=len(values))))
    null = (signs @ values) / len(values)
    ci_half_width = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    return {
        "n": len(values), "mean_delta_r": effect,
        "ci95_low": effect - ci_half_width, "ci95_high": effect + ci_half_width,
        "p_exact_two_sided": np.mean(np.abs(null) >= abs(effect) - 1e-12),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data / "run_manifest.json").read_text())
    transfer_metadata = json.loads((args.transfer / "run_metadata.json").read_text())
    assert "nsd_individual20k_adamw_accum1_20261123" in transfer_metadata["checkpoint_root"]
    meta_path = args.data / "task-images_metadata.csv"
    meta = pd.read_csv(meta_path)
    assert meta.image_name.is_unique
    shared = set(meta.loc[meta.unique_or_shared.eq("shared"), "image_name"])
    index_by_name = pd.Series(meta.index, index=meta.image_name)
    full_results = pd.read_csv(args.transfer / "subject_summary.csv")
    full_results = full_results.query("model == 'linear_nsd_sources' and train_size == 300").set_index(["subject", "roi"])
    assert len(full_results) == 20 and full_results.index.is_unique
    rng = np.random.default_rng(SEED)
    rows, matched = [], []
    input_hashes = {}
    reference_indices = None
    for subject in SUBJECTS:
        response_path = args.data / f"all_nc20/main/roi_responses/{subject}.npz"
        with np.load(response_path, allow_pickle=True) as response:
            assert str(response["manifest_sha256"].item()) == manifest["manifest_sha256"]
            labels = response["image_label"].astype(str)
            roi_names = response["roi_names"].astype(str).tolist()
            responses = response["responses"].astype(float)
        names, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        test_ids = [i for i, name in enumerate(names) if name in shared and counts[i] >= 2]
        test_indices = index_by_name.loc[names[test_ids]].to_numpy()
        test_rng = np.random.default_rng(0)
        selected_rows = np.asarray([test_rng.choice(np.flatnonzero(inverse == i), 2, replace=False) for i in test_ids])
        if reference_indices is None:
            reference_indices = test_indices
            is_ood = meta.iloc[test_indices].dataset.eq("OOD").to_numpy()
            natural_indices = np.flatnonzero(~is_ood)
            assert (len(natural_indices), int(is_ood.sum())) == (1121, 371)
            natural_draws = np.asarray([rng.choice(natural_indices, int(is_ood.sum()), replace=False) for _ in range(N_DRAWS)])
        else:
            np.testing.assert_array_equal(test_indices, reference_indices)
        for roi in ROIS:
            fit_path = args.transfer / f"fits/{subject}_{roi}_linear_300.npz"
            input_hashes[fit_path.name] = hashlib.sha256(fit_path.read_bytes()).hexdigest()
            with np.load(fit_path) as fit:
                assert (str(fit["subject"]), str(fit["roi"]), int(fit["train_size"])) == (subject, roi, 300)
                np.testing.assert_array_equal(fit["test_img"], test_indices)
                np.testing.assert_array_equal(fit["source_subjects"], np.arange(1, 9))
                measured = fit["test_true"].astype(float)
                predicted = fit["pred"].astype(float)
                saved_accuracy = fit["acc"]
            assert predicted.shape == (100, 1492) and np.isfinite(predicted).all()
            np.testing.assert_allclose(measured, responses[selected_rows, roi_names.index(roi)].mean(axis=1), atol=1e-7)
            np.testing.assert_allclose(fit_correlations(predicted, measured), saved_accuracy, atol=1e-6)
            np.testing.assert_allclose(saved_accuracy.mean(), full_results.loc[(subject, roi), "r_mean"], atol=1e-6)
            r_ood = fit_correlations(predicted[:, is_ood], measured[is_ood]).mean()
            r_natural = fit_correlations(predicted[:, ~is_ood], measured[~is_ood]).mean()
            rows.append((subject, roi, r_natural, r_ood, r_ood - r_natural))
            draw_r = [fit_correlations(predicted[:, draw], measured[draw]).mean() for draw in natural_draws]
            matched.extend((subject, roi, i, r, r_ood, r_ood - r) for i, r in enumerate(draw_r))
    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["subject", "roi", "r_natural", "r_ood", "delta_r"]
    primary = pd.DataFrame(rows, columns=columns)
    sensitivity = pd.DataFrame(matched, columns=columns[:2] + ["draw"] + columns[2:])
    primary.to_csv(args.out / "participant_roi_accuracy.csv", index=False)
    sensitivity.to_csv(args.out / "equal_size_draws.csv", index=False)
    records = []
    for analysis, frame in [("full", primary), ("equal_size", sensitivity.groupby(["subject", "roi"], as_index=False)[columns[2:]].mean())]:
        subject_means = frame.groupby("subject")[columns[2:]].mean()
        group_rows = [("four_roi_mean", subject_means)] + list(frame.groupby("roi"))
        for roi, group in group_rows:
            records.append({"analysis": analysis, "roi": roi, **group[columns[2:4]].mean().to_dict(), **summarize(group.delta_r)})
    summary = pd.DataFrame(records)
    summary["p_holm_four_roi"] = np.nan
    for analysis in summary.analysis.unique():
        selected = summary.index[(summary.analysis == analysis) & summary.roi.isin(ROIS)]
        sorted_p = summary.loc[selected, "p_exact_two_sided"].sort_values()
        summary.loc[sorted_p.index, "p_holm_four_roi"] = np.minimum(1, np.maximum.accumulate(sorted_p.to_numpy() * np.arange(4, 0, -1)))
    summary.to_csv(args.out / "group_summary.csv", index=False)
    (args.out / "analysis_manifest.json").write_text(json.dumps({
        "protocol_manifest_sha256": manifest["manifest_sha256"],
        "stimulus_metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        "matched_draws": N_DRAWS, "matched_seed": SEED, "n_natural": 1121, "n_ood": 371, "fit_file_hashes": input_hashes,
    }, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
