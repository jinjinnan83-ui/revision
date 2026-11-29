#!/usr/bin/env python3
"""Plot NSD-source and LAION-internal ensemble learning curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CROSS_PATH = ROOT / "results" / "nsd_to_laion_ensemble" / "roi_summary.csv"
LAION_PATH = ROOT / "results" / "model_comparison" / "comparison_table.csv"
OUT_DIR = ROOT / "results" / "nsd_to_laion_ensemble"
ROIS = ["V1v", "FFA1", "EBA", "PPA"]

COLORS = {
    "nsd_linear": "#D55E00",
    "laion_linear": "#0072B2",
    "nsd_average": "#E69F00",
    "laion_average": "#56B4E9",
    "individual": "#000000",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "savefig.facecolor": "white",
        }
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    cross = pd.read_csv(CROSS_PATH)
    cross = cross[
        cross["model"].isin(["linear_nsd_sources", "average_nsd_sources"])
    ].copy()
    cross["model"] = cross["model"].map(
        {
            "linear_nsd_sources": "nsd_linear",
            "average_nsd_sources": "nsd_average",
        }
    )
    cross["r_sd"] = cross["r_sd"].fillna(0.0)

    laion = pd.read_csv(LAION_PATH)
    laion = laion[
        laion["model"].isin(["linear_ensemble", "average", "individual"])
    ].copy()
    laion["model"] = laion["model"].map(
        {
            "linear_ensemble": "laion_linear",
            "average": "laion_average",
            "individual": "individual",
        }
    )
    return cross, laion


def aggregate_mean_panel(frame: pd.DataFrame) -> pd.DataFrame:
    linear = (
        frame[frame["model"].isin(["nsd_linear", "laion_linear"])]
        .groupby(["model", "train_size"], as_index=False)
        .agg(r_mean=("r_mean", "mean"), r_sd=("r_sd", "mean"))
    )
    references = (
        frame[frame["model"].isin(["nsd_average", "laion_average", "individual"])]
        .groupby(["model", "train_size"], as_index=False)
        .agg(r_mean=("r_mean", "mean"), r_sd=("r_sd", "mean"))
    )
    return pd.concat([linear, references], ignore_index=True)


def plot_panel(
    ax,
    frame: pd.DataFrame,
    title: str,
    panel: str,
    *,
    show_ylabel: bool,
) -> None:
    # Linear-ensemble learning curves.
    for model, label, marker, linestyle in [
        ("nsd_linear", "NSD-source OLS → LAION", "o", "-"),
        ("laion_linear", "LAION-internal OLS", "s", "-"),
    ]:
        data = frame[frame["model"] == model].sort_values("train_size")
        ax.errorbar(
            data["train_size"],
            data["r_mean"],
            yerr=data["r_sd"],
            color=COLORS[model],
            marker=marker,
            markersize=3.5,
            markerfacecolor="white",
            markeredgewidth=0.9,
            linewidth=1.5,
            linestyle=linestyle,
            capsize=2,
            elinewidth=0.7,
            label=label,
            zorder=3,
        )

    # Average ensembles require zero target-participant observations, so they
    # are represented as reference levels rather than placed at a fabricated x.
    for model, label, linestyle in [
        ("nsd_average", "NSD-source average", "--"),
        ("laion_average", "LAION-internal average", ":"),
    ]:
        data = frame[frame["model"] == model]
        if data.empty:
            continue
        value = float(data["r_mean"].iloc[0])
        ax.axhline(
            value,
            color=COLORS[model],
            linestyle=linestyle,
            linewidth=1.3,
            label=label,
            zorder=2,
        )

    individual = frame[frame["model"] == "individual"]
    if not individual.empty:
        row = individual.iloc[0]
        ax.scatter(
            [row["train_size"]],
            [row["r_mean"]],
            marker="D",
            s=34,
            color=COLORS["individual"],
            edgecolor="white",
            linewidth=0.5,
            label="LAION individual-20K",
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(8, 28000)
    ax.set_ylim(0.0, 0.66)
    ax.set_xticks([10, 100, 1000, 10000])
    ax.set_xticklabels(["10", "100", "1k", "10k"])
    ax.set_xlabel("Target-participant training pairs")
    if show_ylabel:
        ax.set_ylabel("Held-out Pearson $r$")
    ax.set_title(title, fontweight="bold", pad=7)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        -0.16,
        1.03,
        panel,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )


def main() -> None:
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import v1_analysis

    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--root", type=Path, default=Path.home() / "projects/revision")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    global ROOT, CROSS_PATH, LAION_PATH, OUT_DIR
    ROOT = args.root
    v1_analysis.PROJECT = ROOT
    out_dir = args.out_dir or (v1_analysis.results_root(args.scope) / "figures")
    v1_analysis.assert_v1_path(out_dir, "out_dir")
    v1_root = v1_analysis.results_root(args.scope)
    CROSS_PATH = v1_root / "nsd_to_laion_ensemble" / "roi_summary.csv"
    LAION_PATH = v1_root / "model_comparison" / "comparison_table.csv"
    OUT_DIR = out_dir
    configure_style()
    cross, laion = load_data()
    combined = pd.concat([cross, laion], ignore_index=True)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.35), sharey=True)
    for index, roi in enumerate(ROIS):
        plot_panel(
            axes[index],
            combined[combined["roi"] == roi],
            roi,
            chr(ord("a") + index),
            show_ylabel=index == 0,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=2.8,
        columnspacing=1.8,
    )
    fig.suptitle(
        "Cross-dataset NSD-source ensembles versus LAION-internal ensembles",
        x=0.5,
        y=1.02,
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.075,
        "Points show the mean across available LAION participants; error bars "
        "show SD across participants, and complete-case n is retained in the source tables. "
        "Dashed and dotted horizontal lines denote average ensembles with zero target training pairs.",
        ha="center",
        fontsize=7.5,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.88, bottom=0.19, wspace=0.20)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "fig_nsd_vs_laion_accuracy"
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    print(f"saved {stem}.png")
    print(f"saved {stem}.pdf")
    print(f"saved {stem}.svg")


if __name__ == "__main__":
    main()
