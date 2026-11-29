"""Plot the sensitivity of Linear Ensemble to 100 draws of 300 training pairs."""


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from assemble_adamw_report_figures import COLORS, INPUT, OUT, ROI, ROOT, save

MODEL = "Linear ensemble"


def laion_test_data(subjects):
    data = ROOT / "data/laion_voxelz_v1_main"
    metadata = pd.read_csv(data / "task-images_metadata.csv").set_index("image_name")
    predictions = ROOT / "results/laion_voxelz_v1_adamw_accum1_20261123/individual20k/preds"
    targets, predictors = {}, {}
    test_order = None
    for subject in subjects:
        with np.load(data / f"all_nc20/main/roi_responses/{subject}.npz", allow_pickle=True) as response:
            labels, inverse, counts = np.unique(
                response["image_label"], return_inverse=True, return_counts=True
            )
            shared = metadata.loc[labels, "unique_or_shared"].eq("shared").to_numpy()
            eligible = np.flatnonzero(shared & (counts >= 2))
            rng = np.random.default_rng(0)
            rows = [rng.choice(np.flatnonzero(inverse == idx), 2, replace=False) for idx in eligible]
            image_indices = metadata.index.get_indexer(labels[eligible])
            assert len(image_indices) == 1492 and np.all(image_indices >= 0)
            if test_order is not None:
                np.testing.assert_array_equal(image_indices, test_order)
            test_order = image_indices
            for roi in ROI:
                column = list(response["roi_names"]).index(roi)
                targets[subject, roi] = response["responses"][:, column][rows].astype(float).mean(axis=1)
                vector = np.load(predictions / f"pred_{subject}_{roi}.npy")
                predictors[subject, roi] = vector[image_indices].astype(float)
    return targets, predictors


def repeat_results(dataset):
    benchmark = pd.read_csv(OUT.parent / f"{dataset}_subject_accuracy.csv")
    benchmark = benchmark.query("model == 'linear_ensemble' and train_size == 300")
    n = 8 if dataset == "nsd" else 5
    assert len(benchmark) == n * 4 and benchmark.n_fits.eq(100).all()
    if dataset == "laion":
        targets, predictors = laion_test_data(sorted(benchmark.subject.unique()))
    rows = []
    for row in benchmark.itertuples():
        subject, roi = row.subject, row.roi
        if dataset == "nsd":
            with np.load(INPUT / f"nsd_linear_300/S{subject}_{roi}/size300.npz") as fit:
                assert fit["train_size"] == 300 and fit["target_subject"] == subject and fit["roi"] == roi
                scores = fit["acc"].astype(float)
        else:
            with np.load(INPUT / f"laion_linear/{subject}_{roi}.npz", allow_pickle=True) as fit:
                at_300 = fit["train_sizes"] == 300
                source = np.stack([predictors[str(s), roi] for s in fit["source_subjects"]])
                predicted = fit["coefficients"][at_300] @ source + fit["intercepts"][at_300, None]
            target = targets[subject, roi]
            scores = np.corrcoef(np.vstack([predicted, target]))[:-1, -1]
        assert scores.shape == (100,) and np.isfinite(scores).all()
        np.testing.assert_allclose([scores.mean(), scores.std(ddof=1)], [row.r, row.r_sd_fits], atol=1e-6, rtol=0)
        rows.extend((subject, roi, repeat, value) for repeat, value in enumerate(scores))
    return pd.DataFrame(rows, columns=["subject", "roi", "repeat", "r"])


def plot(dataset, scores, limits):
    grouped = scores.groupby(["subject", "roi"]).r
    summary = grouped.agg(["mean", "std", "min", "max"])
    summary["q25"] = grouped.quantile(.25)
    summary["q75"] = grouped.quantile(.75)
    summary = summary.reset_index()

    figure, axes = plt.subplots(2, 2, figsize=(148.1 / 25.4, 111.3 / 25.4), sharex=True)
    figure.subplots_adjust(left=.13, right=.97, bottom=.11, top=.94, wspace=.26, hspace=.45)
    color = COLORS[MODEL]
    for letter, roi, axis in zip("abcd", ROI, axes.flat):
        panel = summary[summary.roi.eq(roi)]
        y = np.arange(len(panel))
        axis.hlines(y, panel["min"], panel["max"], color="#555555", linewidth=1.05)
        axis.hlines(y, panel.q25, panel.q75, color=color, linewidth=3.1)
        axis.vlines(panel["mean"], y - .14, y + .14, color="#282828", linewidth=1, zorder=3)
        labels = [f"S{s}" if dataset == "nsd" else str(s).removeprefix("sub-") for s in panel.subject]
        axis.set(yticks=y, yticklabels=labels, xlim=limits, ylim=(len(y)-.45, -.55))
        axis.set_title(roi, fontweight="bold", fontsize=10)
        axis.text(-.19, 1.04, letter, transform=axis.transAxes, fontweight="bold", fontsize=12)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(direction="out", labelsize=7)
        if letter in "ac":
            axis.set_ylabel("Participant", fontsize=8, fontweight="bold")
        if letter in "cd":
            axis.set_xlabel("Prediction Accuracy (R)", fontsize=8, fontweight="bold")
    figure.canvas.draw()
    boxes = [axis.get_position().bounds for axis in axes.flat]
    np.testing.assert_allclose([b[2:] for b in boxes], [boxes[0][2:]] * 4)
    np.testing.assert_allclose([boxes[0][0], boxes[1][0]], [boxes[2][0], boxes[3][0]])
    np.testing.assert_allclose([boxes[0][1], boxes[2][1]], [boxes[1][1], boxes[3][1]])
    save(figure, f"Supplement_{dataset.upper()}_Linear_Ensemble_Robustness_300")
    scores.to_csv(OUT / f"{dataset}_linear_ensemble_300_repeat_values.csv", index=False)
    summary.to_csv(OUT / f"{dataset}_linear_ensemble_300_subject_summary.csv", index=False)
    print(dataset, len(scores), summary.groupby("roi")["std"].mean().round(5).to_dict())


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Arial", "axes.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none"})
    repeat_data = {dataset: repeat_results(dataset) for dataset in ("nsd", "laion")}
    limits = (min(d.r.min() for d in repeat_data.values()) - .012,
              max(d.r.max() for d in repeat_data.values()) + .012)
    for dataset, scores in repeat_data.items():
        plot(dataset, scores, limits)
