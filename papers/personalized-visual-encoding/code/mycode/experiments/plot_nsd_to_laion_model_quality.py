"""Render four assessments of NSD-to-LAION model quality."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from assemble_adamw_report_figures import COLORS, OUT, save

ROIS = ["V1v", "FFA1", "EBA", "PPA"]
TRANSFER = OUT.parent / "nsd_to_laion_300_analysis"


def main(combined=False):
    accuracy = pd.read_csv(OUT.parent / "nsd_to_laion_subject_accuracy.csv")
    stability = pd.read_csv(TRANSFER / "calibration_robustness_300.csv")
    isc = pd.read_csv(TRANSFER / "isc_pairs.csv")
    stats = pd.read_csv(TRANSFER / "isc_summary.csv").iloc[0]
    ood = pd.read_csv(OUT.parent / "natural_vs_ood/group_summary.csv").query("analysis == 'full'")
    ood = ood.set_index("roi").loc[["four_roi_mean", *ROIS]]
    assert len(isc) == 40 and len(stability) == 20 and ood.n.eq(5).all()
    coral, gold = COLORS["Linear ensemble"], COLORS["Average ensemble"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .75,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    height_mm = 204 if combined else 145
    fig, axes = plt.subplots(2, 2, figsize=(182/25.4, height_mm/25.4))
    if combined:
        fig.subplots_adjust(left=.11, right=.95, bottom=.076, top=.601, wspace=.46, hspace=.65)
        workflow = fig.add_axes([.057, .686, .894, .291])
        workflow.imshow(plt.imread(OUT / "NSD_to_LAION_Training_Workflow.png"))
        workflow.set_axis_off()
        fig.text(.022, .963, "a", fontsize=11, fontweight="bold")
        fig.add_artist(Rectangle((.021, .028), .958, .642, transform=fig.transFigure,
                                 fill=False, ec="#353535", lw=.65))
        fig.text(.039, .65, "NSD → LAION transfer model quality", fontsize=9.5,
                 fontweight="bold", va="center")
    else:
        fig.subplots_adjust(left=.105, right=.97, bottom=.11, top=.84, wspace=.46, hspace=.65)
        fig.suptitle("NSD → LAION transfer model quality", y=.977, fontsize=14, fontweight="bold")
        fig.text(.5, .91, "8 NSD source participants · 5 LAION target participants · 4 ROIs",
                 ha="center", va="center", fontsize=8)
    titles = ["Prediction accuracy", "300-pair calibration robustness",
              "Prediction consistency", "Natural vs. OOD stimuli"]
    for letter, title, ax in zip("bcde" if combined else "abcd", titles, axes.flat):
        ax.set_title(title, loc="left", pad=7, fontsize=9, fontweight="bold")
        ax.text(-.19, 1.055, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.tick_params(direction="out", length=3)

    ax = axes[0, 0]
    nsd = pd.read_csv(OUT.parent / "nsd_subject_accuracy.csv")
    laion = pd.read_csv(OUT.parent / "laion_subject_accuracy.csv")
    individual = COLORS["Individual-20K"]
    comparisons = [
        (-.22, nsd.query("model == 'individual_20k' and train_size == -1"),
         "NSD Individual", individual, "v", 8),
        (0, laion.query("model == 'individual_20k' and train_size == -1"),
         "LAION Individual", "#578583", "o", 5),
        (.22, accuracy.query("model == 'linear_nsd_sources' and train_size == 300"),
         "NSD → LAION Linear (300)", coral, "s", 5),
    ]
    for offset, panel, label, color, marker, n in comparisons:
        values = panel.pivot(index="roi", columns="subject", values="r").loc[ROIS].to_numpy()
        assert values.shape == (4, n) and np.isfinite(values).all()
        x = np.arange(4) + offset
        ax.scatter((x[:, None] + np.linspace(-.067, .067, n)).ravel(),
                   values.ravel(), s=10, color=color, alpha=.67, linewidth=0)
        ax.scatter(x, values.mean(axis=1), s=26, marker=marker, color=color,
                   edgecolor="#373737", linewidth=.55, zorder=3, label=label)
    ax.set(xticks=range(4), xticklabels=ROIS, ylabel="Test Pearson r", xlim=(-.50, 3.50))
    upper = max(panel.r.max() for _, panel, _, _, _, _ in comparisons)
    lower = min(panel.r.min() for _, panel, _, _, _, _ in comparisons)
    ax.set_ylim(lower-.025, upper+.15)
    ax.legend(loc="upper right", fontsize=7, frameon=False, borderaxespad=.2)

    ax = axes[0, 1]
    for y, roi in enumerate(ROIS):
        values = stability.loc[stability.roi.eq(roi), "sd_r"].to_numpy()
        ax.scatter(values, y + np.linspace(-.15, .15, len(values)), s=19, color=coral, alpha=.75, linewidth=0)
        ax.vlines(values.mean(), y-.23, y+.23, color="#262626", linewidth=1.35)
    ax.set(yticks=range(4), yticklabels=ROIS, ylim=(3.5,-.5),
           xlim=(0, max(.05, stability.sd_r.max()+.004)), xlabel="Within-participant SD of test r (100 fits)")

    ax = axes[1, 0]
    x, y = isc.measured_isc, isc.linear_isc
    ax.scatter(x, y, s=17, color=coral, alpha=.83, edgecolor="white", linewidth=.25, zorder=3)
    line = np.array([x.min(), x.max()])
    ax.plot(line, np.polyval(np.polyfit(x, y, 1), line), color="#3d3d3d", linewidth=.85)
    ax.axhline(1, color=gold, linewidth=1, linestyle="--")
    ax.text(.97, .94, "Average: ISC = 1", transform=ax.transAxes, ha="right", fontsize=7)
    ax.text(.04, .055, f"Linear: r = {stats.consistency_r:.3f}, p = {stats.p_exact_subject_two_sided:.4f}",
            transform=ax.transAxes, fontsize=7)
    ax.set(xlabel="Measured ISC", ylabel="Predicted ISC", ylim=(min(.72,y.min()-.045),1.047))

    ax = axes[1, 1]
    ax.axvline(0, color="#888888", linewidth=.8, linestyle="--", zorder=0)
    for y, row in enumerate(ood.itertuples()):
        color = "#252525" if y == 0 else coral
        ax.hlines(y, row.ci95_low, row.ci95_high, color=color, linewidth=1)
        ax.scatter(row.mean_delta_r, y, color=color, s=24, marker="D" if y == 0 else "o", zorder=3)
    ax.set(yticks=range(5), yticklabels=["4-ROI mean", *ROIS], ylim=(4.55,-.55),
           xlim=(-.12,.13), xticks=[-.10,-.05,0,.05,.10], xlabel="Difference in test r (OOD − natural)")
    ax.get_yticklabels()[0].set_fontweight("bold")

    fig.canvas.draw()
    boxes = np.array([axis.get_position().bounds for axis in axes.flat])
    np.testing.assert_allclose(boxes[:, 2:], np.repeat(boxes[:1, 2:], 4, axis=0))
    np.testing.assert_allclose(boxes[:2, 0], boxes[2:, 0])
    np.testing.assert_allclose(boxes[[0, 2], 1], boxes[[1, 3], 1])
    stem = "NSD_to_LAION_Workflow_and_Model_Quality" if combined else "NSD_to_LAION_Model_Quality"
    save(fig, stem)


if __name__ == "__main__":
    main()
    main(combined=True)
