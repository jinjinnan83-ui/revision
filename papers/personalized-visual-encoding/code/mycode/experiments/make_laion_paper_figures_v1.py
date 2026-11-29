#!/usr/bin/env python3
"""Render LAION versions of the paper's Figs. 2-4.

Figure contract
---------------
Fig. 2: Does ensemble accuracy approach individual-20K as target data grow?
Fig. 3: At 300 target presentations, how do the five encoding models differ
        across participants in each ROI?
Fig. 4: Do accurate predictions also preserve between-participant ISC patterns?

All quantitative panels use the LAION session-z results. The visual grammar
follows Gu et al. (2022), but the figures do not claim exact equivalence when
the available design differs (5 participants; no aligned noise ceilings).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd


try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    PANEL_ALIGNMENT_AVAILABLE = True
except ImportError:
    PANEL_ALIGNMENT_AVAILABLE = False

    def require_matplotlib_panel_alignment(*args, **kwargs):
        """Optional alignment QA when the local skill runtime is absent."""
        del args, kwargs
        return None


ROIS = ("FFA1", "EBA", "PPA", "V1v")
PARTICIPANTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
MODELS = (
    "individual_20k",
    "scratch",
    "finetuned",
    "linear_ensemble",
    "average_ensemble",
)
FIGURE3_MODELS = MODELS + ("across_nc", "within_nc")
LABELS = {
    "individual_20k": "Individual-20K",
    "scratch": "Scratch",
    "finetuned": "Finetuned",
    "linear_ensemble": "Linear ensemble",
    "average_ensemble": "Average ensemble",
    "across_nc": "Across-subject NC",
    "within_nc": "Within-subject NC",
}
ISC_MODELS = {
    "individual": "Individual-20K",
    "scratch": "Scratch",
    "finetuned": "Finetuned",
    "linear": "Linear ensemble",
}
COLORS = {
    "individual_20k": "#A775C4",
    "scratch": "#526AA5",
    "finetuned": "#6FC36B",
    "linear_ensemble": "#F06A63",
    "average_ensemble": "#F5A54A",
    "across_nc": "#555555",
    "within_nc": "#B39B76",
}
ISC_COLORS = {
    "individual": COLORS["individual_20k"],
    "scratch": COLORS["scratch"],
    "finetuned": COLORS["finetuned"],
    "linear": COLORS["linear_ensemble"],
}
MARKERS = {
    "individual_20k": "v",
    "scratch": "o",
    "finetuned": "^",
    "linear_ensemble": "s",
    "average_ensemble": "D",
}
FIG3_COMPARISONS_BY_ROI = {
    "FFA1": {
        ("individual_20k", "within_nc"),
        ("scratch", "linear_ensemble"),
        ("scratch", "across_nc"),
        ("finetuned", "across_nc"),
        ("linear_ensemble", "within_nc"),
    },
    "EBA": {
        ("individual_20k", "across_nc"),
        ("scratch", "linear_ensemble"),
        ("scratch", "across_nc"),
        ("finetuned", "across_nc"),
        ("linear_ensemble", "within_nc"),
    },
    "PPA": {
        ("individual_20k", "within_nc"),
        ("scratch", "linear_ensemble"),
        ("scratch", "across_nc"),
        ("finetuned", "across_nc"),
        ("linear_ensemble", "within_nc"),
    },
    "V1v": {
        ("individual_20k", "within_nc"),
        ("scratch", "linear_ensemble"),
        ("scratch", "across_nc"),
        ("finetuned", "across_nc"),
        ("linear_ensemble", "within_nc"),
    },
}

MM_PER_INCH = 25.4
FIGURE2_WIDTH_MM = 148.1
FIGURE2_HEIGHT_MM = 111.3
FIGURE3_WIDTH_MM = 169.5
FIGURE3_HEIGHT_MM = 127.2
FIGURE4_WIDTH_MM = 169.5
FIGURE4_HEIGHT_MM = 102.2


plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.75
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False
plt.rcParams["xtick.major.width"] = 0.75
plt.rcParams["ytick.major.width"] = 0.75
plt.rcParams["xtick.major.size"] = 2.5
plt.rcParams["ytick.major.size"] = 2.5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def panel_label(axis: plt.Axes, label: str) -> None:
    offset = ScaledTranslation(
        -7 / 72,
        3 / 72,
        axis.figure.dpi_scale_trans,
    )
    axis.text(
        0,
        1,
        label,
        transform=axis.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def save_bundle(
    figure: plt.Figure,
    output_stem: Path,
    *,
    include_tiff: bool = True,
    alignment_options: dict | None = None,
    require_panel_labels: bool = True,
) -> list[Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        figure,
        json_out=output_stem.with_suffix(".alignment.json"),
        overlay_svg=output_stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=require_panel_labels,
        strict=True,
        **(alignment_options or {}),
    )
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    figure.savefig(svg_path)
    figure.savefig(pdf_path)
    figure.savefig(png_path, dpi=600)
    outputs = [svg_path, pdf_path, png_path]
    if include_tiff:
        tiff_path = output_stem.with_suffix(".tiff")
        figure.savefig(tiff_path, dpi=600)
        outputs.append(tiff_path)
    plt.close(figure)
    return outputs


def load_accuracy(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "subject",
        "roi",
        "model",
        "train_size",
        "r",
        "n_fits",
        "r_sd_fits",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns in {path}: {required - set(frame.columns)}")
    unknown_rois = set(frame["roi"]) - set(ROIS)
    if unknown_rois:
        raise ValueError(f"Unexpected ROIs in {path}: {sorted(unknown_rois)}")
    unknown_subjects = set(frame["subject"].astype(str)) - set(PARTICIPANTS)
    if unknown_subjects:
        raise ValueError(
            f"Unexpected participants in {path}: {sorted(unknown_subjects)}"
        )
    keys = ["model", "roi", "train_size"]
    if frame.duplicated(keys + ["subject"]).any():
        raise ValueError(f"Duplicate participant rows in {path}")
    counts = frame.groupby(keys).size()
    if counts.gt(len(PARTICIPANTS)).any():
        raise ValueError(f"Participant count exceeds the five available subjects in {path}")
    return frame


def values(
    data: pd.DataFrame,
    model: str,
    roi: str,
    train_size: int,
) -> pd.Series:
    selected = data[
        data["model"].eq(model)
        & data["roi"].eq(roi)
        & data["train_size"].eq(train_size)
    ].set_index("subject")["r"]
    return selected[np.isfinite(selected.to_numpy(dtype=float))].sort_index()


def complete_case_subjects(
    data: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    roi: str,
    sizes: dict[str, int],
) -> list[str]:
    subject_sets = [
        set(values(data, model, roi, sizes[model]).index)
        for model in MODELS
    ]
    for column in ("across_subject_nc", "within_subject_nc"):
        selected = noise_ceiling[
            noise_ceiling["roi"].eq(roi)
        ].set_index("subject")[column]
        subject_sets.append(
            set(
                selected[
                    np.isfinite(selected.to_numpy(dtype=float))
                ].index
            )
        )
    return sorted(set.intersection(*subject_sets))


def pair_count_to_n(pair_count: int) -> int | None:
    discriminant = 1 + 8 * pair_count
    root = int(round(np.sqrt(discriminant)))
    if root * root != discriminant or (1 + root) % 2:
        return None
    return (1 + root) // 2


def validate_pair_counts(pairs: pd.DataFrame) -> pd.DataFrame:
    required = {"model", "roi", "pair"}
    if not required.issubset(pairs.columns):
        raise ValueError(
            f"ISC pair table missing columns {sorted(required - set(pairs.columns))}"
        )
    if pairs.duplicated(["model", "roi", "pair"]).any():
        raise ValueError("ISC pair table contains duplicate model/ROI/pair rows")
    counts = (
        pairs.groupby(["model", "roi"], as_index=False)["pair"]
        .nunique()
        .rename(columns={"pair": "n_pairs"})
    )
    invalid = [
        (row.model, row.roi, int(row.n_pairs))
        for row in counts.itertuples()
        if (
            pair_count_to_n(int(row.n_pairs)) is None
            or pair_count_to_n(int(row.n_pairs)) > len(PARTICIPANTS)
        )
    ]
    if invalid:
        raise ValueError(f"Invalid triangular ISC pair counts: {invalid}")
    return counts


def draw_break(axis: plt.Axes, x: float) -> None:
    kwargs = {
        "transform": axis.get_xaxis_transform(),
        "color": "black",
        "clip_on": False,
        "linewidth": 0.75,
    }
    axis.plot([x - 0.07, x + 0.05], [-0.025, 0.025], **kwargs)
    axis.plot([x + 0.05, x + 0.17], [-0.025, 0.025], **kwargs)


def make_figure2(
    data: pd.DataFrame,
    output_stem: Path,
    *,
    outer_frame: bool = False,
) -> None:
    figure = plt.figure(
        figsize=(FIGURE2_WIDTH_MM / MM_PER_INCH, FIGURE2_HEIGHT_MM / MM_PER_INCH)
    )
    grid = GridSpec(
        2,
        2,
        figure=figure,
        left=0.08,
        right=0.985,
        top=0.94,
        bottom=0.14,
        wspace=0.30,
        hspace=0.72,
    )
    positions = {0: 0, -1: 12}
    positions.update({size: index for index, size in enumerate(SIZES, start=1)})
    # Keep separate labels because 20K is handled by the detached marker.
    tick_positions = [0, 2, 4, 6, 8, 10, 12]
    tick_labels = ["0", "50", "200", "400", "600", "800", "20K"]

    for panel_index, roi in enumerate(("FFA1", "EBA", "PPA", "V1v")):
        axis = figure.add_subplot(grid[panel_index // 2, panel_index % 2])
        for model in ("scratch", "finetuned", "linear_ensemble"):
            summary = data[
                data["model"].eq(model) & data["roi"].eq(roi)
            ].groupby("train_size")["r"].agg(["mean", "std"])
            summary = summary.reindex(SIZES)
            if not summary["mean"].notna().any():
                continue
            axis.errorbar(
                [positions[size] for size in SIZES],
                summary["mean"],
                yerr=summary["std"],
                color=COLORS[model],
                marker=MARKERS[model],
                markersize=3.2,
                linewidth=1.15,
                elinewidth=0.65,
                capsize=2.0,
                alpha=0.95,
                label=LABELS[model],
                zorder=3,
            )

        for model, size in (
            ("individual_20k", -1),
            ("average_ensemble", 0),
        ):
            participant_values = values(data, model, roi, size)
            if participant_values.empty:
                continue
            axis.errorbar(
                positions[size],
                participant_values.mean(),
                yerr=participant_values.std(ddof=1),
                color=COLORS[model],
                marker=MARKERS[model],
                markersize=4.3,
                linestyle="none",
                elinewidth=0.75,
                capsize=2.2,
                alpha=0.9,
                label=LABELS[model],
                zorder=4,
            )

        axis.set_xlim(-0.65, 12.65)
        axis.set_ylim(-0.22, 0.80)
        axis.set_xticks(tick_positions, tick_labels)
        axis.set_yticks(np.arange(-0.2, 0.81, 0.2))
        axis.set_xlabel("Training presentations")
        if panel_index % 2 == 0:
            axis.set_ylabel("Prediction Accuracy (R)")
        axis.set_title(roi, fontsize=8, fontweight="bold", pad=3)
        draw_break(axis, 0.63)
        draw_break(axis, 10.67)
        panel_label(axis, "abcd"[panel_index])

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[model],
            marker=MARKERS[model],
            markersize=4,
            linewidth=0,
            label=LABELS[model],
        )
        for model in MODELS
    ]
    figure.legend(
        handles=handles,
        loc="center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.50),
        fontsize=7,
        handletextpad=0.35,
        columnspacing=1.25,
        frameon=True,
        edgecolor="#666666",
        facecolor="white",
    )
    if outer_frame:
        figure.add_artist(
            patches.Rectangle(
                (0.012, 0.012),
                0.976,
                0.976,
                transform=figure.transFigure,
                fill=False,
                edgecolor="#D9D9D9",
                linewidth=0.6,
            )
        )
    save_bundle(figure, output_stem)


def make_figure3(
    data: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    posthoc: pd.DataFrame,
    output_stem: Path,
) -> None:
    figure = plt.figure(
        figsize=(FIGURE3_WIDTH_MM / MM_PER_INCH, FIGURE3_HEIGHT_MM / MM_PER_INCH)
    )
    grid = GridSpec(
        2,
        2,
        figure=figure,
        left=0.08,
        right=0.985,
        top=0.82,
        bottom=0.17,
        wspace=0.24,
        hspace=0.48,
    )
    sizes = {
        "individual_20k": -1,
        "scratch": 300,
        "finetuned": 300,
        "linear_ensemble": 300,
        "average_ensemble": 0,
    }
    for panel_index, roi in enumerate(("FFA1", "EBA", "PPA", "V1v")):
        axis = figure.add_subplot(grid[panel_index // 2, panel_index % 2])
        for model_index, model in enumerate(FIGURE3_MODELS):
            if model == "across_nc":
                participant_values = noise_ceiling[
                    noise_ceiling["roi"].eq(roi)
                ].set_index("subject")["across_subject_nc"].reindex(
                    sorted(data["subject"].unique())
                ).to_numpy()
            elif model == "within_nc":
                participant_values = noise_ceiling[
                    noise_ceiling["roi"].eq(roi)
                ].set_index("subject")["within_subject_nc"].reindex(
                    sorted(data["subject"].unique())
                ).to_numpy()
            else:
                participant_values = values(
                    data,
                    model,
                    roi,
                    sizes[model],
                ).to_numpy()
            participant_values = participant_values[
                np.isfinite(participant_values)
            ]
            if len(participant_values):
                jitter = np.linspace(-0.12, 0.12, len(participant_values))
                axis.scatter(
                    model_index + jitter,
                    participant_values,
                    s=17,
                    color=COLORS[model],
                    edgecolor="white",
                    linewidth=0.3,
                    alpha=0.82,
                    zorder=3,
                )
                mean = float(participant_values.mean())
                axis.plot(
                    [model_index - 0.17, model_index + 0.17],
                    [mean, mean],
                    color=COLORS[model],
                    linewidth=1.4,
                    linestyle="--",
                    zorder=5,
                )

        significant = posthoc[
            posthoc["roi"].eq(roi)
            & posthoc["q_fdr_within_roi"].lt(0.05)
            & posthoc.apply(
                lambda row: (row["model_a"], row["model_b"])
                in FIG3_COMPARISONS_BY_ROI[roi],
                axis=1,
            )
        ].copy()
        significant["left"] = significant["model_a"].map(
            {model: index for index, model in enumerate(FIGURE3_MODELS)}
        )
        significant["right"] = significant["model_b"].map(
            {model: index for index, model in enumerate(FIGURE3_MODELS)}
        )
        significant["span"] = significant["right"] - significant["left"]
        significant = significant.sort_values(
            ["span", "left", "right"],
            ascending=[True, True, True],
        )
        levels: list[list[tuple[int, int]]] = []
        for row in significant.itertuples():
            left, right = int(row.left), int(row.right)
            for level_index, occupied in enumerate(levels):
                if all(right < occupied_left or left > occupied_right
                       for occupied_left, occupied_right in occupied):
                    occupied.append((left, right))
                    significant.loc[row.Index, "level"] = level_index
                    break
            else:
                significant.loc[row.Index, "level"] = len(levels)
                levels.append([(left, right)])

        lower, upper = axis.dataLim.intervaly
        ymin = min(0.0, np.floor(lower / 0.2) * 0.2) if np.isfinite(lower) else 0.0
        ymax = 1.0 if roi == "PPA" or upper > 0.8 else 0.8
        for row in significant.itertuples():
            y = ymax + (ymax - ymin) * (0.05 + 0.15 * row.level)
            axis.plot(
                [row.left + 0.08, row.right - 0.08], [y, y],
                color="#2D2D2D", linewidth=0.5, clip_on=False, zorder=6,
            )
            axis.annotate(
                row.stars, ((row.left + row.right) / 2, y), xytext=(0, 1.4),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", annotation_clip=False, zorder=7,
            )

        box = axis.get_position()
        axis.set_position([box.x0, box.y0, box.width, box.height * 0.72])
        axis.set_xlabel(
            roi,
            fontsize=7.4,
            fontweight="bold",
            labelpad=3,
        )
        axis.set_xticks(range(len(FIGURE3_MODELS)), labels=[""] * len(FIGURE3_MODELS))
        axis.set_ylim(ymin, ymax)
        axis.set_yticks(np.arange(ymin, ymax + 0.01, 0.2))
        axis.tick_params(axis="y", pad=3.5)
        axis.set_ylabel("Prediction Accuracy (R)")
        panel_label(axis, "abcd"[panel_index])

    handles = [
        patches.Patch(
            facecolor=COLORS[model],
            edgecolor=COLORS[model],
            linewidth=1.5,
            alpha=0.42,
            label=LABELS[model],
        )
        for model in FIGURE3_MODELS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        bbox_to_anchor=(0.5, 0.025),
        fontsize=5.5,
        handlelength=1.0,
        handletextpad=0.25,
        columnspacing=0.55,
        frameon=True,
        fancybox=False,
        edgecolor="#222222",
    )
    panel_boxes = [axis.get_position() for axis in figure.axes]
    figure.add_artist(
        patches.Rectangle(
            (
                min(box.x0 for box in panel_boxes) - 0.075,
                min(box.y0 for box in panel_boxes) - 0.10,
            ),
            max(box.x1 for box in panel_boxes)
            - min(box.x0 for box in panel_boxes)
            + 0.075,
            max(box.y1 for box in panel_boxes)
            - min(box.y0 for box in panel_boxes)
                + 0.29,
            transform=figure.transFigure,
            fill=False,
            edgecolor="#222222",
            linewidth=0.75,
        )
    )
    figure.text(
        0.06,
        0.93,
        "LAION subjects\n(in-distribution)",
        fontsize=7.2,
        fontweight="bold",
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
    )
    save_bundle(figure, output_stem)


def make_figure4(
    pairs: pd.DataFrame,
    summary: pd.DataFrame,
    output_stem: Path,
) -> None:
    validate_pair_counts(pairs)

    figure = plt.figure(
        figsize=(FIGURE4_WIDTH_MM / MM_PER_INCH, FIGURE4_HEIGHT_MM / MM_PER_INCH)
    )
    grid = figure.add_gridspec(
        2, 2, left=0.10, right=0.98, bottom=0.12, top=0.84,
        wspace=0.36, hspace=0.88,
    )
    figure.suptitle(
        "LAION subjects (in-distribution)", fontsize=8.5, fontweight="bold", y=0.98,
    )
    for panel_index, model in enumerate(ISC_MODELS):
        axis = figure.add_subplot(grid[panel_index // 2, panel_index % 2])
        label = "bcde"[panel_index]
        panel_label(axis, label)
        selected = pairs[pairs["model"].eq(model)]
        if selected.empty:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.5,
                0.5,
                "unavailable",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=7,
                color="#555555",
            )
            axis.set_title(ISC_MODELS[model], fontsize=8, fontweight="bold", pad=3)
            continue
        x = selected["isc_measurement"].to_numpy()
        y = selected["isc_prediction"].to_numpy()
        axis.scatter(
            x,
            y,
            s=9,
            color=ISC_COLORS[model],
            alpha=0.52,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
        )
        has_fit = len(x) >= 2 and len(np.unique(x)) >= 2
        if has_fit:
            slope, intercept = np.polyfit(x, y, 1)
            line_x = np.linspace(float(np.min(x)), float(np.max(x)), 100)
            axis.plot(
                line_x,
                slope * line_x + intercept,
                color="#3C3C3C",
                linewidth=0.65,
                zorder=4,
            )
        axis.set_xlim(0.2, 0.8)
        axis.set_xticks(np.arange(0.2, 0.81, 0.2))
        if model == "individual":
            axis.set_ylim(0.5, 1.0)
            axis.set_yticks(np.arange(0.5, 1.01, 0.1))
        elif model == "scratch":
            axis.set_ylim(0.0, 1.0)
            axis.set_yticks(np.arange(0.0, 1.01, 0.2))
        elif model == "finetuned":
            axis.set_ylim(0.2, 1.0)
            axis.set_yticks(np.arange(0.2, 1.01, 0.2))
        else:
            axis.set_ylim(0.7, 1.0)
            axis.set_yticks(np.arange(0.7, 1.01, 0.1))

        result_rows = summary[summary["model"].eq(model)]
        result = None if result_rows.empty else result_rows.iloc[0]
        adjusted_p = (
            float(result["fdr_q"])
            if result is not None and pd.notna(result["fdr_q"])
            else float("nan")
        )
        p_text = (
            "p = n/a"
            if pd.isna(adjusted_p)
            else "p < 0.001"
            if adjusted_p < 0.001
            else f"p = {adjusted_p:.4f}"
        )
        x_limits = axis.get_xlim()
        y_limits = axis.get_ylim()
        point_x = (x - x_limits[0]) / (x_limits[1] - x_limits[0])
        point_y = (y - y_limits[0]) / (y_limits[1] - y_limits[0])
        if has_fit:
            line_x_axes = (line_x - x_limits[0]) / (x_limits[1] - x_limits[0])
            line_y_axes = (
                slope * line_x + intercept - y_limits[0]
            ) / (y_limits[1] - y_limits[0])
        candidates = [
            (0.04, 0.96, "left", "top", (0.04, 0.37, 0.76, 0.97)),
            (0.96, 0.96, "right", "top", (0.63, 0.96, 0.76, 0.97)),
            (0.04, 0.08, "left", "bottom", (0.04, 0.37, 0.06, 0.27)),
            (0.96, 0.08, "right", "bottom", (0.63, 0.96, 0.06, 0.27)),
        ]
        if model in ("finetuned", "linear"):
            candidates.insert(0, candidates.pop(3))

        def annotation_conflicts(
            bounds: tuple[float, float, float, float],
        ) -> tuple[int, int]:
            x0, x1, y0, y1 = bounds
            point_conflicts = int(
                np.count_nonzero(
                    (point_x >= x0)
                    & (point_x <= x1)
                    & (point_y >= y0)
                    & (point_y <= y1)
                )
            )
            line_conflicts = (
                int(
                    np.count_nonzero(
                        (line_x_axes >= x0)
                        & (line_x_axes <= x1)
                        & (line_y_axes >= y0)
                        & (line_y_axes <= y1)
                    )
                )
                if has_fit
                else 0
            )
            return line_conflicts, point_conflicts

        annotation_x, annotation_y, annotation_ha, annotation_va, _ = min(
            candidates,
            key=lambda candidate: annotation_conflicts(candidate[4]),
        )
        axis.text(
            annotation_x,
            annotation_y,
            (
                f"r = {result['consistency_r']:.3f}\n{p_text}"
                if result is not None and pd.notna(result["consistency_r"])
                else f"r = n/a\n{p_text}"
            )
            + f"\n{len(x)} pairs",
            transform=axis.transAxes,
            fontsize=6.3,
            ha=annotation_ha,
            va=annotation_va,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
        axis.set_title(ISC_MODELS[model], fontsize=8, fontweight="bold", pad=3)
        axis.set_xlabel("ISC - measurement", labelpad=1)
        axis.set_ylabel("ISC - prediction")

    save_bundle(figure, output_stem)


def write_captions(path: Path) -> None:
    path.write_text(
        """# LAION Fig. 2–4 captions

## Figure 2 | Training-data efficiency across ROIs

LAION-fMRI encoding-model accuracy in FFA1, EBA, PPA and V1v as the number
of target-participant image-response presentations increases from 10 to 800.
The line colors encode Individual-20K, Scratch, Finetuned and Linear
ensemble, respectively. Individual-20K is shown in the detached right slot and
the zero-fit Average ensemble in the detached left slot. Symbols and lines show
the mean across the available participants in each condition; vertical bars
show ±1 SD. The exact complete-case n for each ROI is reported in the source
data. The linear
ensemble was evaluated as the participant-level mean of 100 independently
sampled OLS fits. Two-sided exact Wilcoxon signed-rank tests against
Individual-20K were performed at every training size when at least four
complete pairs were available. The minimum attainable two-sided p value
depends on the actual complete-case n (0.1250 for n=4 and 0.0625 for n=5);
the per-ROI n and p values are reported in the source data. No significance
markers are drawn, and their absence must not be interpreted as equivalence.

## Figure 3 | Model comparison at 300 presentations

Prediction accuracy and noise ceilings in FFA1, EBA, PPA and V1v. Each dot is
one participant and the horizontal bar is the group mean. Individual-20K uses
the full available training set and Average ensemble uses zero
target-participant training presentations. Scratch, Finetuned and Linear
ensemble use 300 image-response presentations. Across-subject NC is the
correlation between a participant's measured target and the mean target of
the other four participants. Within-subject NC is the correlation between
the same two-presentation target used by the model and one additional distinct
presentation of each test image. Friedman omnibus tests were run separately
within each ROI only when all five participants had complete data; ROIs with
fewer than five complete participants are descriptive only. For tested ROIs,
all 21 pairwise comparisons among the seven displayed groups used Conover-Iman
tests on the Friedman rank scale and BH-FDR corrected within each ROI. To
match the five comparison bars displayed in the source figure,
the plotted overlays use the same five contrast families per ROI; their
complete results are retained in the source-data table. Asterisks denote
q <= 0.05, 0.01, 0.001 and 0.0001, respectively.

## Figure 4 | Preservation of inter-participant differences

For each ROI and participant pair,
the model computes the Pearson correlation between the two measured response
vectors (ISC-measurement) and between the two predicted response vectors
(ISC-prediction). b–e, Prediction consistency for Individual-20K, Scratch,
Finetuned and Linear ensemble. Each point combines one ROI with one available
participant pair; a complete five-participant ROI contributes ten pairs, so a
fully available panel has 40 points. The actual pair count and complete-case n
are reported in the source data. Lines are least-squares fits when at least two
pairs are available.
Displayed r values are Pearson correlations across these points. Unadjusted
p values use one-sided permutation tests with 10,000 pair-label permutations
within ROI; displayed p values are BH-FDR adjusted across the five model
families. The
Average ensemble is omitted because its predictions are nearly identical
across participants and its consistency is not an individualization result.
Only the in-distribution LAION result panels (b–e) are shown. Matched
cross-dataset Scratch and Finetuned models are unavailable.

## Shared analysis notes

- Dataset: LAION-fMRI session-z results.
- Participants: sub-01, sub-03, sub-05, sub-06, sub-07.
- Test set: 1,492 shared images; each test target averages two presentations.
- Linear-ensemble repeats: 100 OLS fits per participant × ROI × training size.
- Pairwise accuracy comparisons use the participant as the paired unit; the
  100 fits are averaged within participant and never treated as independent n.
- Across- and within-subject noise ceilings use session-z responses.
- Figure dimensions follow the 300-dpi source artwork: Fig. 2 is 148.1 ×
  111.3 mm, Fig. 3 is 169.5 × 127.2 mm, and Fig. 4 is 169.5 × 157.2 mm.
  Fig. 4 uses a 169.5 × 102.2 mm canvas for the four result panels.
""",
        encoding="utf-8",
    )


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import v1_analysis

    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--root", type=Path, default=Path.home() / "projects/revision")
    parser.add_argument("--analysis-dir", type=Path, default=None)
    parser.add_argument("--isc-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    v1_analysis.PROJECT = root
    analysis_dir = args.analysis_dir or v1_analysis.results_root(args.scope) / "paper_significance"
    isc_dir = args.isc_dir or v1_analysis.results_root(args.scope) / "isc"
    output_dir = args.out_dir or v1_analysis.results_root(args.scope) / "figures"
    v1_analysis.assert_v1_path(analysis_dir, "analysis_dir")
    v1_analysis.assert_v1_path(isc_dir, "isc_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    accuracy = load_accuracy(analysis_dir / "accuracy_subject_values.csv")
    noise_ceiling = pd.read_csv(
        analysis_dir / "noise_ceiling_subject_values.csv"
    )
    friedman = pd.read_csv(analysis_dir / "fig3_friedman.csv")
    posthoc = pd.read_csv(analysis_dir / "fig3_pairwise_posthoc.csv")
    pairs = pd.read_csv(isc_dir / "isc_pairs.csv")
    isc_summary = pd.read_csv(isc_dir / "isc_summary.csv")

    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    accuracy.to_csv(source_dir / "figure2_accuracy.csv", index=False)
    accuracy[
        accuracy["model"].isin(MODELS)
        & (
            accuracy["train_size"].isin((300, 0, -1))
        )
    ].to_csv(source_dir / "figure3_accuracy_300.csv", index=False)
    noise_ceiling.to_csv(source_dir / "figure3_noise_ceiling.csv", index=False)
    pairs.to_csv(source_dir / "figure4_isc_pairs.csv", index=False)
    friedman.to_csv(source_dir / "figure3_friedman.csv", index=False)
    posthoc.to_csv(source_dir / "figure3_pairwise_posthoc.csv", index=False)

    make_figure2(accuracy, output_dir / "Figure2_LAION")
    make_figure3(
        accuracy,
        noise_ceiling,
        posthoc,
        output_dir / "Figure3_LAION",
    )
    make_figure4(
        pairs,
        isc_summary,
        output_dir / "Figure4_LAION",
    )
    write_captions(output_dir / "FIGURE_CAPTIONS.md")
    figure3_sizes = {
        "individual_20k": -1,
        "scratch": 300,
        "finetuned": 300,
        "linear_ensemble": 300,
        "average_ensemble": 0,
    }
    analysis_n_by_roi = {
        roi: len(
            complete_case_subjects(
                accuracy,
                noise_ceiling,
                roi,
                figure3_sizes,
            )
        )
        for roi in ROIS
    }

    manifest = {
        "dataset": "LAION-fMRI, voxel-z v1",
        "participant_pool": 5,
        "analysis_n_by_roi": analysis_n_by_roi,
        "rois": list(ROIS),
        "training_sizes": list(SIZES),
        "fig3_pairwise_scope": "all 21 pairs among seven displayed groups",
        "figure_dimensions_mm": {
            "Figure2_LAION": [FIGURE2_WIDTH_MM, FIGURE2_HEIGHT_MM],
            "Figure3_LAION": [FIGURE3_WIDTH_MM, FIGURE3_HEIGHT_MM],
            "Figure4_LAION": [FIGURE4_WIDTH_MM, FIGURE4_HEIGHT_MM],
        },
        "panel_alignment": (
            "available" if PANEL_ALIGNMENT_AVAILABLE else "unavailable"
        ),
        "linear_ensemble_fits_per_cell": 100,
        "uncertainty": "SD across available complete-case participants",
        "test_images": 1492,
        "test_presentations_per_image": 2,
        "input_files": {
            str(path.relative_to(root)): sha256_file(path)
            for path in (
                analysis_dir / "accuracy_subject_values.csv",
                analysis_dir / "fig3_friedman.csv",
                analysis_dir / "fig3_pairwise_posthoc.csv",
                analysis_dir / "noise_ceiling_subject_values.csv",
                isc_dir / "isc_pairs.csv",
                isc_dir / "isc_summary.csv",
                    )
        },
        "figure_contracts": {
            "Figure2_LAION": (
                "Small-data ensemble accuracy approaches individual-20K "
                "without claiming equivalence under n=5."
            ),
            "Figure3_LAION": (
                "Friedman and Conover-Iman inference are reported only for "
                "ROIs with five complete participants; smaller complete-case "
                "ROIs are descriptive."
            ),
            "Figure4_LAION": (
                "Accuracy and between-participant ISC preservation are distinct; "
                "Individual-20K and Linear ensemble retain positive consistency."
            ),
        },
        "limitations": [
            "Only five participants were available.",
            "Exact two-sided Wilcoxon tests use the actual ROI-specific "
            "complete-case n; the minimum attainable p is 0.1250 for n=4 "
            "and 0.0625 for n=5.",
            "Noise ceilings use one additional presentation for the "
            "within-subject estimate.",
            "Fig. 4 contains the available in-distribution LAION block only; "
            "matched cross-dataset Scratch and Finetuned models are unavailable.",
            "Session-z normalization differs from the original paper target scale.",
        ],
    }
    (output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
