#!/usr/bin/env python3
"""Redraw the NSD replication figures with the original paper layout and style."""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata, t as student_t, wilcoxon

SKILL_SCRIPTS = Path("/Users/isa/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


ROIS = ("FFA1", "EBA", "PPA", "V1v")
TRAIN_SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
MODEL_ORDER = (
    "Individual-20K",
    "Scratch",
    "Fine-tuned",
    "Linear ensemble",
    "Average ensemble",
    "Across NC",
    "Within NC",
)
COLORS = {
    "Individual-20K": "#C58AC9",
    "Scratch": "#6F80C7",
    "Fine-tuned": "#7DCE72",
    "Linear ensemble": "#EF7C6B",
    "Average ensemble": "#F6B23F",
    "Across NC": "#5A5A5A",
    "Within NC": "#C8A96B",
}
MARKERS = {
    "Individual-20K": "v",
    "Scratch": "o",
    "Fine-tuned": "^",
    "Linear ensemble": "s",
    "Average ensemble": "D",
}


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


def bh_adjust(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1.0, ranked)
    return adjusted


def exact_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.allclose(a, b):
        return 1.0
    return float(
        wilcoxon(
            a,
            b,
            alternative="two-sided",
            method="exact",
            zero_method="wilcox",
        ).pvalue
    )


def style_axis(axis: plt.Axes, *, grid: bool = False) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(1.25)
    axis.spines["bottom"].set_linewidth(1.25)
    axis.tick_params(
        axis="both",
        direction="in",
        width=1.05,
        length=4.5,
        labelsize=9.3,
    )
    if grid:
        axis.grid(color="#E6E6E6", linewidth=0.55, zorder=0)


def load_data(project: Path):
    individual = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted(
                (project / "results" / "nsd_individual20k" / "results")
                .glob("S*_*.csv")
            )
        ],
        ignore_index=True,
    )
    small_all = pd.read_csv(
        project / "results" / "nsd_small_data_report" / "all_results.csv"
    )
    small_summary = pd.read_csv(
        project / "results" / "nsd_small_data_report"
        / "summary_by_method_roi_size.csv"
    )
    linear_all = pd.read_csv(
        project / "results" / "nsd_ensemble_raw_report"
        / "linear_subject_results.csv"
    )
    linear_summary = pd.read_csv(
        project / "results" / "nsd_ensemble_raw_report" / "linear_summary.csv"
    )
    average = pd.read_csv(
        project / "results" / "nsd_ensemble_raw_report"
        / "average_subject_results.csv"
    )
    average_summary = pd.read_csv(
        project / "results" / "nsd_ensemble_raw_report" / "average_summary.csv"
    )
    noise = pd.read_csv(
        project / "results" / "nsd_figure3_input"
        / "nsd_noise_ceiling_subject_values.csv"
    )
    return {
        "individual": individual,
        "small_all": small_all,
        "small_summary": small_summary,
        "linear_all": linear_all,
        "linear_summary": linear_summary,
        "average": average,
        "average_summary": average_summary,
        "noise": noise,
    }


def significance_stars_for_curve(
    data: dict,
    roi: str,
    method: str,
    train_size: int,
) -> str:
    individual = data["individual"]
    target = individual.loc[individual["roi"].eq(roi)].set_index("subject")[
        "test_r"
    ]
    if method in ("scratch", "finetuned"):
        selected = data["small_all"].loc[
            data["small_all"]["roi"].eq(roi)
            & data["small_all"]["method"].eq(method)
            & data["small_all"]["train_size"].eq(train_size)
        ]
        values = selected.set_index("subject")["test_r"]
    elif method == "linear":
        selected = data["linear_all"].loc[
            data["linear_all"]["roi"].eq(roi)
            & data["linear_all"]["train_size"].eq(train_size)
        ]
        values = selected.set_index("subject")["replication_linear_r"]
    else:
        raise ValueError(method)
    paired = pd.concat(
        [target.rename("individual"), values.rename("model")],
        axis=1,
    )
    if paired.isna().any().any():
        raise ValueError(f"{roi}/{method}/{train_size}: incomplete paired data")
    return star_text(
        exact_wilcoxon_p(paired["model"], paired["individual"])
    )


def make_figure2(project: Path, output_dir: Path) -> Path:
    data = load_data(project)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10.5,
            "axes.linewidth": 1.25,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.42), facecolor="white")
    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.16,
        top=0.965,
        wspace=0.25,
        hspace=0.52,
    )
    x_positions = np.array([0, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900])
    tick_labels = ["0", "", "", "100", "200", "300", "400", "500", "600", "700", "800", "20K"]

    for axis, roi in zip(axes.flat, ROIS):
        small = data["small_summary"]
        for method, label in (
            ("scratch", "Scratch"),
            ("finetuned", "Fine-tuned"),
        ):
            rows = small.loc[
                small["roi"].eq(roi) & small["method"].eq(method)
            ].sort_values("train_size")
            axis.errorbar(
                rows["train_size"],
                rows["test_r_mean"],
                yerr=rows["test_r_sd"],
                color=COLORS[label],
                marker=MARKERS[label],
                markerfacecolor=COLORS[label],
                markeredgecolor=COLORS[label],
                markersize=5.7,
                linewidth=1.35,
                elinewidth=0.85,
                capsize=2.8,
                zorder=3,
            )

        linear = data["linear_summary"].loc[
            data["linear_summary"]["roi"].eq(roi)
        ].sort_values("train_size")
        axis.errorbar(
            linear["train_size"],
            linear["replication_linear_r_mean"],
            yerr=linear["replication_linear_r_std"],
            color=COLORS["Linear ensemble"],
            marker=MARKERS["Linear ensemble"],
            markerfacecolor=COLORS["Linear ensemble"],
            markeredgecolor=COLORS["Linear ensemble"],
            markersize=5.7,
            linewidth=1.35,
            elinewidth=0.85,
            capsize=2.8,
            zorder=3,
        )

        average = data["average_summary"].loc[
            data["average_summary"]["roi"].eq(roi)
        ].iloc[0]
        axis.errorbar(
            [0],
            [average["replication_average_r_mean"]],
            yerr=[average["replication_average_r_std"]],
            color=COLORS["Average ensemble"],
            marker=MARKERS["Average ensemble"],
            markerfacecolor=COLORS["Average ensemble"],
            markeredgecolor=COLORS["Average ensemble"],
            markersize=5.7,
            linewidth=0,
            elinewidth=0.85,
            capsize=2.8,
            zorder=4,
        )

        individual = data["individual"].loc[
            data["individual"]["roi"].eq(roi), "test_r"
        ]
        axis.errorbar(
            [900],
            [individual.mean()],
            yerr=[individual.std(ddof=1)],
            color=COLORS["Individual-20K"],
            marker=MARKERS["Individual-20K"],
            markerfacecolor=COLORS["Individual-20K"],
            markeredgecolor=COLORS["Individual-20K"],
            markersize=5.8,
            linewidth=0,
            elinewidth=0.85,
            capsize=2.8,
            zorder=4,
        )

        # Significance stars match the paper: one color-coded row per tested model.
        star_levels = (
            {
                "Scratch": 0.65,
                "Fine-tuned": 0.72,
                "Linear ensemble": 0.79,
            }
            if roi in ("PPA", "V1v")
            else {
                "Scratch": 0.61,
                "Fine-tuned": 0.69,
                "Linear ensemble": 0.77,
            }
        )
        for label, method in (
            ("Scratch", "scratch"),
            ("Fine-tuned", "finetuned"),
            ("Linear ensemble", "linear"),
        ):
            for train_size in TRAIN_SIZES:
                stars = significance_stars_for_curve(
                    data, roi, method, train_size
                )
                if stars:
                    axis.text(
                        train_size,
                        star_levels[label],
                        stars,
                        color=COLORS[label],
                        ha="center",
                        va="center",
                        fontsize=5.8,
                        fontweight="bold",
                        clip_on=False,
                    )

        axis.set_xlim(-45, 935)
        axis.set_ylim(-0.22, 0.82)
        axis.set_xticks(x_positions)
        axis.set_xticklabels(tick_labels)
        axis.tick_params(axis="x", pad=7)
        axis.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
        axis.set_xlabel("Training size", fontsize=10.5, fontweight="bold")
        axis.set_ylabel(
            "Prediction accuracy (R)", fontsize=10.5, fontweight="bold"
        )
        axis.set_title(roi, fontsize=12, fontweight="bold", pad=10)
        style_axis(axis)

        # Broken x-axis marks between 800 and 20K.
        axis.plot(
            (0.915, 0.935),
            (-0.025, 0.025),
            color="#111111",
            linewidth=1.15,
            clip_on=False,
            transform=axis.transAxes,
        )
        axis.plot(
            (0.915, 0.935),
            (0.975, 1.025),
            color="#111111",
            linewidth=1.15,
            clip_on=False,
            transform=axis.transAxes,
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[label],
            marker=MARKERS[label],
            markerfacecolor=COLORS[label],
            markeredgecolor=COLORS[label],
            markersize=6,
            linewidth=1.3,
            label=label,
        )
        for label in (
            "Individual-20K",
            "Scratch",
            "Fine-tuned",
            "Linear ensemble",
            "Average ensemble",
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        edgecolor="#111111",
        facecolor="white",
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.02),
        handlelength=1.5,
        columnspacing=1.6,
    )
    output = output_dir / "figure2_exact_style"
    require_matplotlib_panel_alignment(
        fig,
        json_out=output.with_suffix(".alignment-layout.json"),
        overlay_svg=output.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return output.with_suffix(".png")


def conover_pairs(data: dict, roi: str) -> dict[tuple[str, str], float]:
    individual = data["individual"]
    values = {
        "Individual-20K": individual.loc[
            individual["roi"].eq(roi)
        ].set_index("subject")["test_r"],
    }
    small = data["small_all"]
    small = small.loc[small["train_size"].eq(300)]
    values["Scratch"] = small.loc[
        small["roi"].eq(roi) & small["method"].eq("scratch")
    ].set_index("subject")["test_r"]
    values["Fine-tuned"] = small.loc[
        small["roi"].eq(roi) & small["method"].eq("finetuned")
    ].set_index("subject")["test_r"]
    linear = data["linear_all"]
    values["Linear ensemble"] = linear.loc[
        linear["roi"].eq(roi) & linear["train_size"].eq(300)
    ].set_index("subject")["replication_linear_r"]
    average = data["average"]
    values["Average ensemble"] = average.loc[
        average["roi"].eq(roi)
    ].set_index("subject")["replication_average_r"]
    noise = data["noise"]
    noise_roi = noise.loc[noise["roi"].eq(roi)].set_index("subject")
    values["Across NC"] = noise_roi["across_subject_nc"]
    values["Within NC"] = noise_roi["within_subject_nc"]

    wide = pd.concat(
        [values[model].rename(model) for model in MODEL_ORDER],
        axis=1,
    )
    if wide.isna().any().any():
        raise ValueError(f"{roi}: incomplete model comparison table")
    ranks = np.vstack(
        [rankdata(row, method="average") for row in wide.to_numpy()]
    )
    n_subjects, n_models = ranks.shape
    rank_sums = ranks.sum(axis=0)
    pooled = (
        np.sum(ranks**2)
        - n_subjects * n_models * (n_models + 1) ** 2 / 4.0
    ) / (n_subjects * n_models - 1)
    df = (n_subjects - 1) * (n_models - 1)
    standard_error = np.sqrt(
        2.0 * n_subjects * pooled / ((n_subjects - 1) * (n_models - 1))
    )
    pairs = list(combinations(range(n_models), 2))
    p_values = []
    for left, right in pairs:
        statistic = (rank_sums[left] - rank_sums[right]) / standard_error
        p_values.append(2.0 * student_t.sf(abs(statistic), df))
    q_values = bh_adjust(p_values)
    return {
        (MODEL_ORDER[left], MODEL_ORDER[right]): float(q)
        for (left, right), q in zip(pairs, q_values)
    }


def make_figure3(project: Path, output_dir: Path) -> Path:
    data = load_data(project)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10.0,
            "axes.linewidth": 1.25,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.42), facecolor="white")
    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        bottom=0.13,
        top=0.965,
        wspace=0.25,
        hspace=0.38,
    )
    small = data["small_all"].loc[
        data["small_all"]["train_size"].eq(300)
    ]
    linear = data["linear_all"].loc[
        data["linear_all"]["train_size"].eq(300)
    ]
    bracket_pairs = [
        ("Individual-20K", "Scratch"),
        ("Individual-20K", "Fine-tuned"),
        ("Individual-20K", "Linear ensemble"),
        ("Individual-20K", "Average ensemble"),
        ("Scratch", "Fine-tuned"),
        ("Scratch", "Linear ensemble"),
        ("Fine-tuned", "Linear ensemble"),
        ("Linear ensemble", "Average ensemble"),
        ("Average ensemble", "Across NC"),
        ("Across NC", "Within NC"),
    ]

    for panel_index, (axis, roi) in enumerate(zip(axes.flat, ROIS)):
        values = {
            "Individual-20K": data["individual"].loc[
                data["individual"]["roi"].eq(roi), "test_r"
            ].to_numpy(),
            "Scratch": small.loc[
                small["roi"].eq(roi) & small["method"].eq("scratch"),
                "test_r",
            ].to_numpy(),
            "Fine-tuned": small.loc[
                small["roi"].eq(roi) & small["method"].eq("finetuned"),
                "test_r",
            ].to_numpy(),
            "Linear ensemble": linear.loc[
                linear["roi"].eq(roi), "replication_linear_r"
            ].to_numpy(),
            "Average ensemble": data["average"].loc[
                data["average"]["roi"].eq(roi), "replication_average_r"
            ].to_numpy(),
            "Across NC": data["noise"].loc[
                data["noise"]["roi"].eq(roi), "across_subject_nc"
            ].to_numpy(),
            "Within NC": data["noise"].loc[
                data["noise"]["roi"].eq(roi), "within_subject_nc"
            ].to_numpy(),
        }
        for position, model in enumerate(MODEL_ORDER):
            sample = np.asarray(values[model], dtype=float)
            jitter = np.linspace(-0.12, 0.12, len(sample))
            axis.scatter(
                position + jitter,
                sample,
                s=18,
                color=COLORS[model],
                alpha=0.88,
                edgecolor="none",
                zorder=3,
            )
            axis.hlines(
                sample.mean(),
                position - 0.23,
                position + 0.23,
                color=COLORS[model],
                linewidth=1.15,
                linestyles="dashed",
                zorder=4,
            )

        ymax = 1.0 if roi == "PPA" else 0.8
        box = axis.get_position()
        axis.set_position([box.x0, box.y0, box.width, box.height * 0.75])
        axis.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
        axis.set_ylim(0.0, ymax)
        axis.set_xticks(range(len(MODEL_ORDER)), labels=[""] * len(MODEL_ORDER))
        axis.set_ylabel(
            "Prediction accuracy (R)", fontsize=10.2, fontweight="bold"
        )
        axis.set_xlabel(roi, fontsize=10.2, fontweight="bold", labelpad=1)
        axis.text(
            -0.10,
            1.05,
            "abcd"[panel_index],
            transform=axis.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        style_axis(axis)

        q_values = conover_pairs(data, roi)
        levels: list[list[tuple[int, int]]] = []
        for left, right in sorted(
            [(MODEL_ORDER.index(a), MODEL_ORDER.index(b)) for a, b in bracket_pairs],
            key=lambda span: (span[1] - span[0], span[0]),
        ):
            stars = star_text(q_values[MODEL_ORDER[left], MODEL_ORDER[right]])
            if not stars:
                continue
            for level, occupied in enumerate(levels):
                if all(right < a or left > b for a, b in occupied):
                    occupied.append((left, right))
                    break
            else:
                level = len(levels)
                levels.append([(left, right)])
            y = ymax * (1.04 + 0.11 * level)
            axis.plot(
                [left + 0.08, right - 0.08], [y, y],
                color="#222222", linewidth=0.55, clip_on=False,
            )
            axis.annotate(
                stars, ((left + right) / 2, y), xytext=(0, 1.5),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold", annotation_clip=False,
            )

    legend_handles = [
        Patch(facecolor=COLORS[model], label=model) for model in MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=7,
        frameon=True,
        edgecolor="#111111",
        facecolor="white",
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.012),
        columnspacing=0.9,
        handlelength=1.8,
    )
    output = output_dir / "figure3_exact_style"
    require_matplotlib_panel_alignment(
        fig,
        json_out=output.with_suffix(".alignment-layout.json"),
        overlay_svg=output.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return output.with_suffix(".png")


def upper_triangle(values: np.ndarray) -> np.ndarray:
    correlations = np.corrcoef(values)
    return correlations[np.triu_indices(values.shape[0], 1)]


def make_figure4(project: Path, output_dir: Path, isc_npz: Path | None) -> Path:
    summary = pd.read_csv(
        project / "results" / "nsd_ensemble_raw_report"
        / "all_model_isc_summary_five_model_20261121.csv"
    ).set_index("model")
    arrays = np.load(isc_npz, allow_pickle=False) if isc_npz else None
    if arrays is None:
        raise RuntimeError("A complete all_model_isc.npz is required for Figure 4")

    measured = arrays["measured"]
    measured_points = np.concatenate(
        [upper_triangle(measured[:, index, :]) for index in range(4)]
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.0,
            "axes.linewidth": 1.05,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(7.2, 4.33), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, left=0.09, right=0.985, bottom=0.10, top=0.87,
        wspace=0.39, hspace=0.80,
    )
    panels = (
        ("individual-20k", "Individual-20K", fig.add_subplot(grid[0, 0]), "b"),
        ("scratch", "Scratch", fig.add_subplot(grid[0, 1]), "c"),
        ("finetuned", "Fine-tuned", fig.add_subplot(grid[1, 0]), "d"),
        ("linear-ensemble", "Linear ensemble", fig.add_subplot(grid[1, 1]), "e"),
    )
    fig.suptitle("NSD subjects (in-distribution)", fontsize=11.5, fontweight="bold")

    axis_limits = {
        "Individual-20K": ((0.2, 0.8), (0.5, 1.0)),
        "Scratch": ((0.2, 0.8), (0.0, 1.0)),
        "Fine-tuned": ((0.2, 0.8), (0.2, 1.0)),
        "Linear ensemble": ((0.2, 0.8), (0.7, 1.0)),
    }
    for key, label, axis, letter in panels:
        repeat_points = arrays[f"{key}_repeat_points"]
        repeat_r = arrays[f"{key}_repeat_r"]
        representative = int(np.argmin(np.abs(repeat_r - repeat_r.mean())))
        y_points = repeat_points[representative].reshape(-1)
        axis.scatter(
            measured_points,
            y_points,
            s=9,
            color=COLORS[label],
            alpha=0.82,
            edgecolor="none",
            zorder=3,
        )
        slope, intercept = np.polyfit(measured_points, y_points, 1)
        fit_x = np.linspace(measured_points.min(), measured_points.max(), 100)
        axis.plot(
            fit_x,
            slope * fit_x + intercept,
            color="#111111",
            linewidth=0.9,
            zorder=4,
        )
        xlim, ylim = axis_limits[label]
        axis.set_xlim(*xlim)
        axis.set_ylim(*ylim)
        axis.set_xticks([0.2, 0.4, 0.6, 0.8])
        ystep = 0.2 if label in ("Scratch", "Fine-tuned") else 0.1
        axis.set_yticks(np.arange(ylim[0], ylim[1] + 0.01, ystep))
        axis.set_xlabel("ISC - measurement", fontsize=9.2, fontweight="bold")
        axis.set_ylabel("ISC - prediction", fontsize=9.2, fontweight="bold")
        axis.tick_params(axis="x", pad=5)
        axis.tick_params(axis="y", pad=2)
        axis.set_title(label, fontsize=10.5, fontweight="bold", pad=12)
        axis.text(
            -0.16,
            1.08,
            letter,
            transform=axis.transAxes,
            fontsize=14,
            fontweight="bold",
            va="bottom",
        )
        row = summary.loc[key]
        p_value = (
            float(row["bonferroni_p"])
            if "bonferroni_p" in row and np.isfinite(float(row["bonferroni_p"]))
            else float(row["permutation_p"])
        )
        upper_left = label in ("Individual-20K", "Scratch")
        axis.text(
            0.08 if upper_left else 0.96,
            0.94 if upper_left else 0.07,
            f"r = {float(row['consistency_r']):.4f}\n"
            f"p = {p_value:.2g}",
            transform=axis.transAxes,
            ha="left" if upper_left else "right",
            va="top" if upper_left else "bottom",
            fontsize=7.4,
            fontstyle="italic",
        )
        style_axis(axis)

    output = output_dir / "figure4_exact_style"
    require_matplotlib_panel_alignment(
        fig,
        json_out=output.with_suffix(".alignment-layout.json"),
        overlay_svg=output.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return output.with_suffix(".png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--isc-npz", type=Path, default=None)
    args = parser.parse_args()
    output_dir = (
        args.project_root
        / "output"
        / "nsd_raw_report"
        / "figures"
        / "exact_replication"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    make_figure2(args.project_root, output_dir)
    make_figure3(args.project_root, output_dir)
    if args.isc_npz:
        make_figure4(args.project_root, output_dir, args.isc_npz)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
