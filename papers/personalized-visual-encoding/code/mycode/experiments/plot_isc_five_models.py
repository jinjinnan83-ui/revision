"""Summarize ISC using the available single fits and robustness fits."""
from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd

from assemble_adamw_report_figures import COLORS, INPUT, MAPPING, OUT, ROOT, save
from compute_isc_subset_robustness import ROIS, SEEDS, corr, corr_mat, load_laion, load_nsd
from plot_linear_ensemble_robustness_300 import laion_test_data


def vectors(subjects, measured, predictions, model):
    i, j = np.triu_indices(len(subjects), 1)
    measurement = np.concatenate([corr_mat(np.stack([measured[s, roi] for s in subjects]))[i, j]
                                  for roi in ROIS])
    repeats = np.stack([
        np.concatenate([corr_mat(np.stack([predictions[seed, model, s, roi] for s in subjects]))[i, j]
                        for roi in ROIS])
        for seed in SEEDS
    ])
    return measurement, repeats


MODELS = ("individual_20k", "scratch", "finetuned", "linear_ensemble")


def assemble(dataset):
    base = pd.read_csv(OUT / f"figure4_{dataset.lower()}_isc_pairs.csv")
    if dataset == "NSD":
        root = ROOT / "results/nsd_individual20k_adamw_accum1_20261123/robustness_300"
        subjects, targets, predictions, _ = load_nsd(root)
    else:
        subjects, targets, predictions, _ = load_laion(INPUT / "laion_robustness", ROOT / "data/laion_voxelz_v1_main")
        laion_targets, individual = laion_test_data(subjects)
    i, j = np.triu_indices(len(subjects), 1)
    pair_names = ["-".join(p) for p in combinations(subjects, 2)]
    x = np.concatenate([corr_mat(np.stack([targets[s, roi] for s in subjects]))[i, j] for roi in ROIS])
    first_fit = {}
    for roi in ROIS:
        first_predictions = []
        for subject in subjects:
            if dataset == "NSD":
                with np.load(INPUT / f"nsd_linear_300/{subject}_{roi}/size300.npz") as fit:
                    np.testing.assert_allclose(fit["test_true"], targets[subject, roi])
                    first_predictions.append(fit["pred"][0].astype(float))
            else:
                np.testing.assert_allclose(laion_targets[subject, roi], targets[subject, roi])
                with np.load(INPUT / f"laion_linear/{subject}_{roi}.npz", allow_pickle=True) as fit:
                    index = np.flatnonzero(fit["train_sizes"] == 300)[0]
                    assert fit["seeds"][index] == 7
                    source = np.stack([individual[str(s), roi] for s in fit["source_subjects"]])
                    first_predictions.append(fit["coefficients"][index] @ source + fit["intercepts"][index])
        first_fit[roi] = corr_mat(np.stack(first_predictions))[i, j]
    pairs, rows = [], []
    for model in MODELS:
        source = "saved prediction set"
        if model in ("scratch", "finetuned", "linear_ensemble"):
            if model == "linear_ensemble":
                y = np.concatenate([first_fit[roi] for roi in ROIS])
                source = "repeat 0"
            else:
                _, repeats = vectors(subjects, targets, predictions, model)
                y = repeats[0]
                source = f"subset seed {SEEDS[0]}"
            frame = pd.DataFrame(dict(model=model, roi=np.repeat(ROIS, len(pair_names)),
                                      pair=np.tile(pair_names, 4), isc_measurement=x, isc_prediction=y))
        else:
            frame = base[base.model.eq(model)].copy()
        pairs.append(frame)
        rows.append((model, len(frame), corr(frame.isc_measurement.to_numpy(), frame.isc_prediction.to_numpy()), source))
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(
        rows, columns=["model", "n_pair_roi_points", "consistency_r", "prediction_source"])


ROI_MARKERS = {"V1v": "o", "FFA1": "^", "EBA": "s", "PPA": "D"}


def draw_isc_panel(ax, dataset, pairs, row, xlim):
    base_label = MAPPING[row.model]
    display_label = "Full Individual" if (dataset == "LAION" and row.model == "individual_20k") else base_label
    d = pairs[pairs.model.eq(row.model)]
    x, y = d.isc_measurement, d.isc_prediction
    for roi, marker in ROI_MARKERS.items():
        points = d[d.roi.eq(roi)]
        assert len(points) == len(d) // len(ROI_MARKERS)
        ax.scatter(points.isc_measurement, points.isc_prediction, marker=marker, s=14,
                   alpha=.82, color=COLORS[base_label], edgecolors="#454545", linewidths=.24)
    xx = np.array([x.min(),x.max()])
    ax.plot(xx, np.polyval(np.polyfit(x,y,1),xx), color="#444444", lw=.65)
    ax.set_xlim(xlim)
    ax.set_title(f"{display_label}\nr = {row.consistency_r:.3f}", fontsize=8, linespacing=1.30)
    ax.set_ylabel("ISC-prediction", labelpad=2)
    ax.set_xlabel("ISC-measurement", labelpad=2)
    ax.tick_params(length=2.5)


def main():
    plt.rcParams.update({"font.family":"Arial", "pdf.fonttype":42, "svg.fonttype":"none",
                         "axes.spines.top":False, "axes.spines.right":False, "font.size":7})
    fig = plt.figure(figsize=(195/25.4, 191/25.4))
    fig.add_artist(Polygon([(.675,.973),(.986,.973),(.986,.368),(.014,.368),(.014,.68),(.675,.68)],
                           closed=True, fill=False, transform=fig.transFigure, lw=.7, ec="#333333"))
    fig.add_artist(Rectangle((.014,.058), .972,.300, fill=False,
                             transform=fig.transFigure, lw=.7, ec="#333333"))
    fig.text(.692,.943,"NSD subjects (in-distribution)",fontsize=8.8,fontweight="bold")
    fig.text(.032,.338,"LAION subjects (within-dataset evaluation)",fontsize=8.8,fontweight="bold")
    workflow = fig.add_axes([.045,.695,.605,.268])
    art = plt.imread(OUT / "Figure4a_ISC_Doodle.png")
    workflow.imshow(art)
    workflow.set_axis_off()
    fig.text(.026,.948,"a",fontsize=11,fontweight="bold")
    layouts = [
        [(.746,.731,.211,.153),(.081,.424,.224,.177),(.411,.424,.224,.177),(.739,.424,.224,.177)],
        [(x,.108,.167,.152) for x in (.081,.320,.559,.798)],
    ]
    all_pairs, all_stats = [], []
    letters = iter("bcdefghi")
    for index, dataset in enumerate(("NSD", "LAION")):
        pairs, stats = assemble(dataset)
        all_pairs.append(pairs.assign(dataset=dataset))
        all_stats.append(stats.assign(dataset=dataset))
        x_min, x_max = pairs.isc_measurement.min(), pairs.isc_measurement.max()
        for bounds, row in zip(layouts[index], stats.itertuples()):
            ax = fig.add_axes(bounds)
            left, bottom, _, height = bounds
            fig.text(left-.049,bottom+height+.038,next(letters),fontsize=10,fontweight="bold")
            draw_isc_panel(ax, dataset, pairs, row, (x_min-.018, x_max+.018))
    handles = [Line2D([], [], marker=marker, linestyle="none", markerfacecolor="#777777",
                      markeredgecolor="#454545", markeredgewidth=.4, markersize=4.4, label=roi)
               for roi, marker in ROI_MARKERS.items()]
    fig.legend(handles=handles, fontsize=7, loc="lower center",
               bbox_to_anchor=(.5, .019), ncol=4, frameon=False, handletextpad=.4)
    save(fig, "Figure4_NSD_and_LAION_ISC_Single_Fit")
    pd.concat(all_pairs).to_csv(OUT / "figure4_single_fit_panel_isc_pairs.csv", index=False)
    combined = pd.concat(all_stats)
    combined.to_csv(OUT / "figure4_single_fit_panel_isc_summary.csv", index=False)
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
