#!/usr/bin/env python3
"""Build Figure 2 from the NSD replication's subject-level results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
ROIS = ("FFA1", "EBA", "PPA", "V1v")
TRAIN_SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
MODEL_ORDER = (
    "Individual-20K",
    "Scratch",
    "Fine-tuned",
    "Linear ensemble",
    "Average ensemble",
)
COLORS = {
    "Individual-20K": "#C58AC9",
    "Scratch": "#6F80C7",
    "Fine-tuned": "#7DCE72",
    "Linear ensemble": "#EF7C6B",
    "Average ensemble": "#F6B23F",
}
MARKERS = {
    "Individual-20K": "v",
    "Scratch": "o",
    "Fine-tuned": "^",
    "Linear ensemble": "s",
    "Average ensemble": "D",
}
STAR_Y = {
    "FFA1": {"Linear ensemble": 0.719, "Fine-tuned": 0.686, "Scratch": 0.651},
    "EBA": {"Linear ensemble": 0.701, "Fine-tuned": 0.656, "Scratch": 0.618},
    "PPA": {"Linear ensemble": 0.843, "Fine-tuned": 0.805, "Scratch": 0.767},
    "V1v": {"Linear ensemble": 0.805, "Fine-tuned": 0.760, "Scratch": 0.719},
}

INDIVIDUAL_DIR = ROOT / "results" / "nsd_individual20k" / "results"
SMALL_ALL = ROOT / "results" / "nsd_small_data_report" / "all_results.csv"
SMALL_SUMMARY = (
    ROOT
    / "results"
    / "nsd_small_data_report"
    / "summary_by_method_roi_size.csv"
)
LINEAR_ALL = (
    ROOT / "results" / "nsd_ensemble_raw_report" / "linear_subject_results.csv"
)
LINEAR_SUMMARY = (
    ROOT / "results" / "nsd_ensemble_raw_report" / "linear_summary.csv"
)
AVERAGE_ALL = (
    ROOT / "results" / "nsd_ensemble_raw_report" / "average_subject_results.csv"
)
AVERAGE_SUMMARY = (
    ROOT / "results" / "nsd_ensemble_raw_report" / "average_summary.csv"
)

DATA_OUT = OUT / "fig2_replication_data.csv"
STARS_OUT = OUT / "fig2_replication_significance.csv"
TESTS_OUT = OUT / "fig2_replication_significance_tests.csv"
MANIFEST_OUT = OUT / "fig2_replication_manifest.json"
CAPTION_OUT = OUT / "fig2_replication_caption.md"
PREVIEW_OUT = OUT / "fig2_replication_preview.png"
PREVIEW_PDF = OUT / "fig2_replication_preview.pdf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def star_text(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value <= 0.0001:
        return "****"
    if p_value <= 0.001:
        return "***"
    if p_value <= 0.01:
        return "**"
    if p_value <= 0.05:
        return "*"
    return ""


def exact_wilcoxon_p(a: pd.Series, b: pd.Series) -> tuple[int, float]:
    paired = pd.concat(
        [a.rename("individual"), b.rename("model")], axis=1, join="inner"
    ).dropna()
    if paired.empty:
        return 0, float("nan")
    if np.allclose(paired["model"], paired["individual"]):
        return len(paired), 1.0
    result = wilcoxon(
        paired["model"].to_numpy(),
        paired["individual"].to_numpy(),
        alternative="two-sided",
        method="exact",
        zero_method="wilcox",
    )
    return len(paired), float(result.pvalue)


def load_subject_data():
    individual_paths = sorted(INDIVIDUAL_DIR.glob("S*_*.csv"))
    if len(individual_paths) != 32:
        raise RuntimeError(f"Expected 32 Individual-20K files, got {len(individual_paths)}")
    individual = pd.concat(
        [pd.read_csv(path) for path in individual_paths], ignore_index=True
    )
    small = pd.read_csv(SMALL_ALL)
    linear = pd.read_csv(LINEAR_ALL)
    average = pd.read_csv(AVERAGE_ALL)

    if len(individual) != 32:
        raise RuntimeError(f"Expected 32 Individual-20K rows, got {len(individual)}")
    if len(small) != 640:
        raise RuntimeError(f"Expected 640 Scratch/Fine-tuned rows, got {len(small)}")
    if len(linear) != 320:
        raise RuntimeError(f"Expected 320 Linear rows, got {len(linear)}")
    if len(average) != 32:
        raise RuntimeError(f"Expected 32 Average rows, got {len(average)}")
    return individual, small, linear, average


def aggregate_data(individual, small, linear, average):
    rows = []
    for roi in ROIS:
        values = individual.loc[individual["roi"].eq(roi)].set_index("subject")[
            "test_r"
        ]
        if len(values) != 8:
            raise RuntimeError(f"{roi}: expected 8 Individual-20K subjects")
        rows.append(
            {
                "roi": roi,
                "model": "Individual-20K",
                "train_size": 20000,
                "mean_r": values.mean(),
                "error_r": values.std(ddof=1),
                "source": "replication_subject_data",
                "n_subjects": len(values),
            }
        )

        for method, model in (("scratch", "Scratch"), ("finetuned", "Fine-tuned")):
            selected = small.loc[
                small["roi"].eq(roi) & small["method"].eq(method)
            ]
            for train_size in TRAIN_SIZES:
                cell = selected.loc[selected["train_size"].eq(train_size), "test_r"]
                if len(cell) != 8:
                    raise RuntimeError(
                        f"{roi}/{model}/{train_size}: expected 8 subjects"
                    )
                rows.append(
                    {
                        "roi": roi,
                        "model": model,
                        "train_size": train_size,
                        "mean_r": cell.mean(),
                        "error_r": cell.std(ddof=1),
                        "source": "replication_subject_data",
                        "n_subjects": len(cell),
                    }
                )

        selected = linear.loc[linear["roi"].eq(roi)]
        for train_size in TRAIN_SIZES:
            cell = selected.loc[
                selected["train_size"].eq(train_size), "replication_linear_r"
            ]
            if len(cell) != 8:
                raise RuntimeError(
                    f"{roi}/Linear ensemble/{train_size}: expected 8 subjects"
                )
            rows.append(
                {
                    "roi": roi,
                    "model": "Linear ensemble",
                    "train_size": train_size,
                    "mean_r": cell.mean(),
                    "error_r": cell.std(ddof=1),
                    "source": "replication_subject_data",
                    "n_subjects": len(cell),
                }
            )

        cell = average.loc[
            average["roi"].eq(roi), "replication_average_r"
        ]
        if len(cell) != 8:
            raise RuntimeError(f"{roi}/Average ensemble: expected 8 subjects")
        rows.append(
            {
                "roi": roi,
                "model": "Average ensemble",
                "train_size": 0,
                "mean_r": cell.mean(),
                "error_r": cell.std(ddof=1),
                "source": "replication_subject_data",
                "n_subjects": len(cell),
            }
        )

    frame = pd.DataFrame(rows)
    frame["mean_r"] = frame["mean_r"].round(6)
    frame["error_r"] = frame["error_r"].round(6)
    order = {
        (roi, model, train_size): index
        for index, (roi, model, train_size) in enumerate(
            (roi, model, train_size)
            for roi in ROIS
            for model in MODEL_ORDER
            for train_size in (
                (20000,)
                if model == "Individual-20K"
                else (0,)
                if model == "Average ensemble"
                else TRAIN_SIZES
            )
        )
    }
    frame["_order"] = [
        order[(row.roi, row.model, int(row.train_size))]
        for row in frame.itertuples()
    ]
    return frame.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def validate_summaries(data: pd.DataFrame):
    small_summary = pd.read_csv(SMALL_SUMMARY)
    linear_summary = pd.read_csv(LINEAR_SUMMARY)
    average_summary = pd.read_csv(AVERAGE_SUMMARY)
    checks = []
    for roi in ROIS:
        for method, model in (("scratch", "Scratch"), ("finetuned", "Fine-tuned")):
            source = small_summary.loc[
                small_summary["roi"].eq(roi)
                & small_summary["method"].eq(method)
            ].set_index("train_size")
            generated = data.loc[
                data["roi"].eq(roi) & data["model"].eq(model)
            ].set_index("train_size")
            mean_diff = np.max(
                np.abs(
                    generated["mean_r"].to_numpy()
                    - source.loc[generated.index, "test_r_mean"].to_numpy()
                )
            )
            sd_diff = np.max(
                np.abs(
                    generated["error_r"].to_numpy()
                    - source.loc[generated.index, "test_r_sd"].to_numpy()
                )
            )
            checks.append((roi, model, "mean", float(mean_diff)))
            checks.append((roi, model, "sd", float(sd_diff)))

        source = linear_summary.loc[linear_summary["roi"].eq(roi)].set_index(
            "train_size"
        )
        generated = data.loc[
            data["roi"].eq(roi) & data["model"].eq("Linear ensemble")
        ].set_index("train_size")
        checks.append(
            (
                roi,
                "Linear ensemble",
                "mean",
                float(
                    np.max(
                        np.abs(
                            generated["mean_r"].to_numpy()
                            - source.loc[
                                generated.index, "replication_linear_r_mean"
                            ].to_numpy()
                        )
                    )
                ),
            )
        )
        checks.append(
            (
                roi,
                "Linear ensemble",
                "sd",
                float(
                    np.max(
                        np.abs(
                            generated["error_r"].to_numpy()
                            - source.loc[
                                generated.index, "replication_linear_r_std"
                            ].to_numpy()
                        )
                    )
                ),
            )
        )

        average_row = average_summary.set_index("roi").loc[roi]
        generated_average = data.loc[
            data["roi"].eq(roi) & data["model"].eq("Average ensemble")
        ].iloc[0]
        checks.append(
            (
                roi,
                "Average ensemble",
                "mean",
                float(
                    abs(
                        generated_average["mean_r"]
                        - average_row["replication_average_r_mean"]
                    )
                ),
            )
        )
        checks.append(
            (
                roi,
                "Average ensemble",
                "sd",
                float(
                    abs(
                        generated_average["error_r"]
                        - average_row["replication_average_r_std"]
                    )
                ),
            )
        )

    check_frame = pd.DataFrame(checks, columns=["roi", "model", "statistic", "abs_diff"])
    maximum = float(check_frame["abs_diff"].max())
    if maximum > 1e-6:
        raise RuntimeError(f"Recomputed summaries differ from saved summaries: {maximum}")
    return check_frame


def build_significance(individual, small, linear):
    rows = []
    for roi in ROIS:
        target = individual.loc[individual["roi"].eq(roi)].set_index("subject")[
            "test_r"
        ]
        for model, method in (
            ("Scratch", "scratch"),
            ("Fine-tuned", "finetuned"),
            ("Linear ensemble", "linear"),
        ):
            for train_size in TRAIN_SIZES:
                if method == "linear":
                    selected = linear.loc[
                        linear["roi"].eq(roi)
                        & linear["train_size"].eq(train_size)
                    ]
                    values = selected.set_index("subject")[
                        "replication_linear_r"
                    ]
                else:
                    selected = small.loc[
                        small["roi"].eq(roi)
                        & small["method"].eq(method)
                        & small["train_size"].eq(train_size)
                    ]
                    values = selected.set_index("subject")["test_r"]
                n_pairs, p_value = exact_wilcoxon_p(target, values)
                stars = star_text(p_value)
                rows.append(
                    {
                        "roi": roi,
                        "model": model,
                        "train_size": train_size,
                        "y_r": STAR_Y[roi][model],
                        "stars": stars,
                        "n_pairs": n_pairs,
                        "p_value": p_value,
                        "source": "paired_exact_wilcoxon",
                    }
                )
    return pd.DataFrame(rows)


def render_preview(
    data: pd.DataFrame, stars: pd.DataFrame, *, output_stem: Path | None = None,
    dense_tick: str = "20k", dense_label: str = "Individual-20k"
):
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.3,
            "axes.linewidth": 1.25,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.55), facecolor="white")
    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.06, top=0.925, wspace=0.32, hspace=0.54
    )
    letters = "abcd"
    for panel, (axis, roi) in enumerate(zip(axes.flat, ROIS)):
        for model in MODEL_ORDER:
            rows = data.loc[data["roi"].eq(roi) & data["model"].eq(model)].copy()
            x = rows["train_size"].to_numpy(dtype=float)
            x[x == 0] = -35
            x[x == 20000] = 900
            line_style = (
                "none"
                if model in ("Individual-20K", "Average ensemble")
                else "-"
            )
            axis.errorbar(
                x,
                rows["mean_r"],
                yerr=rows["error_r"],
                color=COLORS[model],
                marker=MARKERS[model],
                markerfacecolor=COLORS[model],
                markeredgecolor=COLORS[model],
                markersize=5.7,
                linewidth=1.0,
                elinewidth=0.75,
                capsize=2.4,
                alpha=0.78,
                linestyle=line_style,
                zorder=3,
            )
            model_stars = stars.loc[
                stars["roi"].eq(roi) & stars["model"].eq(model)
            ]
            for row in model_stars.itertuples():
                axis.text(
                    row.train_size,
                    row.y_r,
                    row.stars,
                    color=COLORS[model],
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    clip_on=False,
                )

        axis.set_xlim(-100, 960)
        axis.set_ylim(-0.34, 0.82)
        axis.spines["bottom"].set_position(("data", 0))
        axis.spines["bottom"].set_visible(False)
        axis.spines["left"].set_bounds(-0.2, 0.8)
        axis.set_xticks([0, 200, 400, 600, 800, 900])
        axis.set_xticklabels(["0", "200", "400", "600", "800", dense_tick])
        axis.tick_params(axis="x", bottom=True)
        axis.get_xticklabels()[0].set_horizontalalignment("right")
        axis.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            tick.set_fontweight("bold")
        axis.set_xlabel("Training size", fontsize=10.5, fontweight="bold")
        axis.xaxis.set_label_coords(0.5, 0.015)
        axis.set_ylabel(
            "Prediction Accuracy (R)", fontsize=10.5, fontweight="bold"
        )
        axis.set_title(roi, fontsize=12, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(direction="out", width=1.05, length=4.5, pad=4.5)
        for left, right in ((-100, 832), (862, 960)):
            axis.plot([left, right], [0, 0], color="black", lw=1.25, zorder=2)
        for x0 in (824, 854):
            axis.plot(
                [x0, x0 + 16],
                [-0.025, 0.025],
                color="black",
                lw=1.2,
                clip_on=False,
                zorder=11,
            )
        axis.text(
            -0.16,
            1.08,
            letters[panel],
            transform=axis.transAxes,
            fontsize=16,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[model],
            marker=MARKERS[model],
            markerfacecolor=COLORS[model],
            markeredgecolor=COLORS[model],
            markersize=6,
            linewidth=1.2,
            label={"Individual-20K": dense_label}.get(
                model, model
            ),
        )
        for model in MODEL_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="center",
        ncol=5,
        bbox_to_anchor=(0.535, 0.497),
        frameon=True,
        edgecolor="black",
        fontsize=8.8,
        fancybox=False,
    )
    if output_stem is None:
        fig.savefig(PREVIEW_OUT, dpi=600, bbox_inches="tight")
        fig.savefig(PREVIEW_PDF, bbox_inches="tight")
    else:
        for extension in (".png", ".pdf", ".svg"):
            fig.savefig(output_stem.with_suffix(extension), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    individual, small, linear, average = load_subject_data()
    data = aggregate_data(individual, small, linear, average)
    summary_checks = validate_summaries(data)
    significance_tests = build_significance(individual, small, linear)

    data.to_csv(DATA_OUT, index=False)
    significance_tests.to_csv(TESTS_OUT, index=False)
    stars = significance_tests.loc[
        significance_tests["stars"].ne(""),
        ["roi", "model", "train_size", "y_r", "stars"],
    ].reset_index(drop=True)
    stars.to_csv(STARS_OUT, index=False)
    render_preview(data, stars)
    CAPTION_OUT.write_text(
        "**Figure 2. Learning curves for personalized visual encoding.** "
        "Curves show the mean Pearson correlation across eight NSD "
        "participants; error bars show one standard deviation across "
        "participants. Significance markers compare Scratch, Fine-tuned and "
        "Linear Ensemble with Individual-20K at the same training size using "
        "unadjusted two-sided exact Wilcoxon signed-rank tests "
        "(`* p < 0.05`, `** p < 0.01`). No multiple-comparison correction "
        "was applied. The 20K point is separated by a broken x-axis.\n",
        encoding="utf-8",
    )

    input_paths = [
        SMALL_ALL,
        SMALL_SUMMARY,
        LINEAR_ALL,
        LINEAR_SUMMARY,
        AVERAGE_ALL,
        AVERAGE_SUMMARY,
    ]
    manifest = {
        "created_by": "replication_figure2/make_figure2_from_results.py",
        "data_rows": len(data),
        "significance_test_rows": len(significance_tests),
        "plotted_significance_rows": len(stars),
        "subjects_per_cell": 8,
        "individual_files": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
            }
            for path in sorted(INDIVIDUAL_DIR.glob("S*_*.csv"))
        ],
        "inputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
            }
            for path in input_paths
        ],
        "maximum_summary_recomputation_difference": float(
            summary_checks["abs_diff"].max()
        ),
        "significance": "two-sided paired exact Wilcoxon signed-rank vs Individual-20K",
        "p_value_adjustment": "none (unadjusted)",
        "caption_file": str(CAPTION_OUT.relative_to(ROOT)),
        "generator_sha256": sha256(Path(__file__).resolve()),
        "protocol": {
            "Individual-20K": {
                "optimizer": "Adam",
                "micro_batch_size": 32,
                "accumulate_gradient": 2,
                "effective_batch_size": 64,
            },
            "Scratch": {
                "optimizer": "AdamW",
                "batch_size": 32,
                "accumulate_gradient": 1,
                "effective_batch_size": 32,
            },
            "Fine-tuned": {
                "optimizer": "AdamW",
                "batch_size": 32,
                "accumulate_gradient": 1,
                "effective_batch_size": 32,
            },
            "note": (
                "Archived Individual-20K results predate the final AdamW "
                "batch-32 protocol and are reported as a documented deviation."
            ),
        },
        "star_thresholds": {
            "****": "p <= 0.0001",
            "***": "p <= 0.001",
            "**": "p <= 0.01",
            "*": "p <= 0.05",
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {DATA_OUT} ({len(data)} rows)")
    print(f"Wrote {STARS_OUT} ({len(stars)} rows)")
    print(f"Wrote {PREVIEW_OUT}")


if __name__ == "__main__":
    main()
