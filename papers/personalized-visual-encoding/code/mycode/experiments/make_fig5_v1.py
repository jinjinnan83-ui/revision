#!/usr/bin/env python3
"""Build a paper-style Fig. 5 for the nonholdout-normalized analyses."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.path import Path as MplPath
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.stats import pearsonr

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    PANEL_ALIGNMENT_AVAILABLE = True
except ImportError:
    PANEL_ALIGNMENT_AVAILABLE = False

    def require_matplotlib_panel_alignment(*args, **kwargs):
        """Optional alignment QA when the local skill runtime is absent."""
        del args, kwargs
        return None


ROOT = Path(__file__).resolve().parents[3]
GENERATED = (
    ROOT
    / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
    / "generated_nonholdout_norm"
)
ANALYSIS = (
    ROOT / "results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
)
OUTPUT = ROOT / "paper_figures/fig5_nonholdout_norm"
ORIGINAL_PANEL_A = ROOT / "presentation_assets/original/fig5.png"
SUBJECTS = [
    ("S1", "sub-01"),
    ("S3", "sub-03"),
    ("S5", "sub-05"),
    ("S6", "sub-06"),
    ("S7", "sub-07"),
]
ROIS = ("OFA", "FFA1", "FFA2")
FIGURE_WIDTH_MM = 183
FIGURE_HEIGHT_MM = 140
SUBJECT_COLORS = {
    "sub-01": "#E9A6A1",
    "sub-03": "#E7C66A",
    "sub-05": "#9FD6A8",
    "sub-06": "#91C7E8",
    "sub-07": "#D5B3E1",
}
ROI_MARKERS = {"OFA": "s", "FFA1": "o", "FFA2": "^"}


def add_panel_label(ax, label: str, x: float = 0.0, y: float = 1.0) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        fontweight="bold",
        clip_on=False,
    )


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = "white",
    edgecolor: str = "#7B7B7B",
    linewidth: float = 0.8,
    fontsize: float = 7,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )


def arrow(ax, start, end, *, color="#4D4D4D", linewidth=0.9, style="-|>"):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=8,
        color=color,
        linewidth=linewidth,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(patch)


def load_paper_panel_a() -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop the provided paper panel and replace labels only."""
    panel_box = (0, 0, 1748, 370)
    image = Image.open(ORIGINAL_PANEL_A).convert("RGB").crop(panel_box)
    draw = ImageDraw.Draw(image)
    regular = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        20,
    )
    model_font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        26,
    )
    title_font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        28,
    )

    # Replace only the original text areas; the underlying diagram is unchanged.
    draw.rectangle((1350, 42, 1670, 92), fill="white")
    draw.text(
        (1370, 48),
        "NeuroGen framework",
        font=title_font,
        fill="black",
    )

    draw.rectangle((1150, 183, 1410, 258), fill=(203, 222, 226))
    model_text = "Linear ensemble"
    model_box = draw.textbbox((0, 0), model_text, font=model_font)
    draw.text(
        ((1150 + 1410 - (model_box[2] - model_box[0])) / 2, 188),
        model_text,
        font=model_font,
        fill="black",
    )
    source_text = "8 NSD sources · 560 LAION pairs"
    source_box = draw.textbbox((0, 0), source_text, font=regular)
    draw.text(
        ((1150 + 1410 - (source_box[2] - source_box[0])) / 2, 228),
        source_text,
        font=regular,
        fill="black",
    )

    draw.rectangle((1420, 276, 1680, 342), fill="white")
    draw.text(
        (1428, 281),
        "LAION subject's regional\nresponse",
        font=regular,
        fill="black",
        spacing=3,
    )
    return image, panel_box


def draw_pipeline(ax) -> None:
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    add_panel_label(ax, "a", x=-0.008, y=1.01)

    ax.add_patch(
        FancyBboxPatch(
            (0.15, 0.05),
            11.7,
            2.45,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#F3F3F3",
            edgecolor="#333333",
            linewidth=1.0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.35, 0.2),
            6.0,
            2.1,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="#FAFAFA",
            edgecolor="#B0B0B0",
            linewidth=0.7,
        )
    )
    ax.text(2.75, 0.29, "BigGAN-deep generator", fontsize=7, fontweight="bold")
    ax.text(
        11.55,
        0.27,
        "NeuroGen framework",
        ha="right",
        fontsize=8,
        fontweight="bold",
    )
    ax.text(
        8.0,
        0.38,
        "Applied to LAION-fMRI target subjects",
        ha="center",
        va="bottom",
        fontsize=5.8,
    )

    # Vectors.
    ax.add_patch(
        FancyBboxPatch(
            (0.75, 1.73),
            1.25,
            0.12,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="#D7B7DF",
            edgecolor="#6F5578",
            linewidth=0.8,
        )
    )
    ax.text(2.08, 1.79, "Noise vector z", fontsize=7, va="center")
    ax.add_patch(
        FancyBboxPatch(
            (0.75, 0.56),
            1.25,
            0.12,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="#E9CF9F",
            edgecolor="#806A3A",
            linewidth=0.8,
        )
    )
    ax.text(2.08, 0.60, "Class vector c", fontsize=7, va="center")
    arrow(ax, (1.375, 1.71), (1.375, 1.43))
    arrow(ax, (1.375, 0.7), (1.375, 0.99))
    rounded_box(ax, 1.58, 1.00, 0.62, 0.48, "Concat", fontsize=6.6)
    arrow(ax, (2.20, 1.24), (2.45, 1.24))

    rounded_box(ax, 2.45, 0.97, 0.85, 0.6, "Linear")
    arrow(ax, (3.30, 1.27), (3.55, 1.27))
    rounded_box(ax, 3.55, 1.02, 2.05, 0.52, "ResBlock × N")
    arrow(ax, (5.60, 1.27), (5.92, 1.27))

    representative = (
        GENERATED / "sub-01_OFA" / "rank_01_class_0265" / "best_image.png"
    )
    with Image.open(representative) as handle:
        thumb = ImageOps.contain(handle.convert("RGB"), (70, 70))
    ax.add_artist(
        AnnotationBbox(
            OffsetImage(np.asarray(thumb), zoom=0.22),
            (6.15, 1.27),
            frameon=False,
            box_alignment=(0.5, 0.5),
        )
    )
    arrow(ax, (6.48, 1.27), (7.0, 1.27))
    rounded_box(
        ax,
        7.0,
        1.0,
        1.55,
        0.55,
        "Encoding model:\nLinear ensemble",
        facecolor="#DDECEF",
        edgecolor="none",
        fontsize=6.3,
    )
    ax.text(
        7.78,
        0.73,
        "8 NSD sources · 560 LAION pairs",
        ha="center",
        va="center",
        fontsize=5.8,
    )
    arrow(ax, (8.55, 1.27), (8.90, 1.27))

    # Stylized head and brain.
    ax.add_patch(
        Ellipse(
            (9.2, 1.25),
            width=0.62,
            height=0.9,
            facecolor="white",
            edgecolor="#333333",
            linewidth=1.0,
        )
    )
    ax.plot(
        [9.0, 9.12, 9.05, 9.22, 9.25, 9.39, 9.35],
        [1.12, 1.26, 1.39, 1.28, 1.48, 1.34, 1.19],
        color="#575757",
        linewidth=0.8,
    )
    ax.scatter([9.40], [1.31], s=14, color="#E5B633", edgecolors="#8A6D13", linewidths=0.4)
    arrow(ax, (9.58, 1.27), (9.9, 1.27))
    rounded_box(
        ax,
        9.86,
        0.89,
        1.72,
        0.76,
        "Predicted\nOFA / FFA1 / FFA2\nresponse",
        facecolor="#F5F5F5",
        edgecolor="#A0A0A0",
        fontsize=6.4,
    )

    feedback_path = MplPath(
        [
            (10.72, 1.69),
            (10.72, 2.24),
            (1.38, 2.24),
            (1.38, 1.94),
        ],
        [
            MplPath.MOVETO,
            MplPath.LINETO,
            MplPath.LINETO,
            MplPath.LINETO,
        ],
    )
    feedback = FancyArrowPatch(
        path=feedback_path,
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=2.0,
        color="#5A91B5",
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(feedback)
    ax.text(
        5.45,
        2.14,
        "Optimize z",
        ha="center",
        va="top",
        fontsize=7,
        color="#2D5E78",
    )


def image_matrix(roi: str, cell_size: int = 256, gap: int = 5) -> tuple[np.ndarray, list[str]]:
    rows = len(SUBJECTS)
    cols = 10
    matrix = np.full(
        (
            rows * cell_size + (rows - 1) * gap,
            cols * cell_size + (cols - 1) * gap,
            3,
        ),
        255,
        dtype=np.uint8,
    )
    for row, (_, subject) in enumerate(SUBJECTS):
        directories = sorted((GENERATED / f"{subject}_{roi}").glob("rank_*"))
        if len(directories) != cols:
            raise RuntimeError(f"{subject}/{roi}: expected 10 rank directories")
        for col, directory in enumerate(directories):
            path = directory / "best_image.png"
            with Image.open(path) as handle:
                image = ImageOps.fit(
                    handle.convert("RGB"),
                    (cell_size, cell_size),
                    method=Image.Resampling.LANCZOS,
                )
            y = row * (cell_size + gap)
            x = col * (cell_size + gap)
            matrix[y : y + cell_size, x : x + cell_size] = np.asarray(image)
    return matrix, [label for label, _ in SUBJECTS]


def draw_image_panel(ax, roi: str, panel_label: str) -> None:
    matrix, row_labels = image_matrix(roi)
    ax.imshow(matrix, extent=(0, 10, len(row_labels), 0), interpolation="lanczos")
    ax.set_title(
        f"{roi} top 10 synthetic images",
        loc="left",
        fontsize=7.2,
        fontweight="bold",
        pad=2.5,
    )
    ax.set_xticks([])
    ax.set_yticks(np.arange(len(row_labels)) + 0.5)
    ax.set_yticklabels(row_labels, fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    add_panel_label(ax, panel_label, x=-0.055, y=1.10)


def load_plot_data() -> pd.DataFrame:
    counts = pd.read_csv(ANALYSIS / "generated_preference_counts.csv")
    truth = pd.read_csv(ANALYSIS / "subject_roi_summary.csv")
    data = counts.merge(
        truth[["subject", "roi", "true_animal_minus_human_t_session_z"]],
        on=["subject", "roi"],
        validate="one_to_one",
    )
    data["animal_person_ratio"] = (
        data["animal_face"] - data["human_face"]
    ) / (data["animal_face"] + data["human_face"])
    return data.sort_values(["subject", "roi"]).reset_index(drop=True)


def draw_scatter(ax, data: pd.DataFrame, r: float, p: float) -> None:
    for row in data.itertuples(index=False):
        ax.scatter(
            row.true_animal_minus_human_t_session_z,
            row.animal_person_ratio,
            marker=ROI_MARKERS[row.roi],
            s=31,
            facecolor=SUBJECT_COLORS[row.subject],
            edgecolor="#555555",
            linewidth=0.55,
            zorder=3,
        )
    x = data["true_animal_minus_human_t_session_z"].to_numpy()
    y = data["animal_person_ratio"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    line_x = np.linspace(x.min(), x.max(), 200)
    ax.plot(line_x, slope * line_x + intercept, color="#333333", linewidth=0.8, zorder=2)
    ax.axhline(0, color="#555555", linestyle=(0, (2, 2)), linewidth=0.7, zorder=1)
    ax.axvline(0, color="#555555", linestyle=(0, (2, 2)), linewidth=0.7, zorder=1)
    ax.set_xlim(-6.5, 2.1)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xticks([-6, -4, -2, 0, 2])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("fMRI t statistic (animal − person)", fontsize=7, labelpad=2)
    ax.set_ylabel("animal − person ratio", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6.3, width=0.7, length=2.5, pad=1.5)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.text(
        0.97,
        0.08,
        f"r = {r:.4f}\np = {p:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
    )
    roi_handles = [
        Line2D(
            [],
            [],
            marker=ROI_MARKERS[roi],
            color="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor="#333333",
            markersize=4,
            label=roi,
        )
        for roi in ROIS
    ]
    legend = ax.legend(
        handles=roi_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        frameon=True,
        fontsize=6.2,
        handletextpad=0.25,
        columnspacing=0.75,
        borderpad=0.3,
    )
    legend.get_frame().set_edgecolor("#555555")
    legend.get_frame().set_linewidth(0.6)
    ax.text(
        0.53,
        1.085,
        "Each color represents a subject.",
        transform=ax.transAxes,
        fontsize=6.2,
        va="center",
    )
    add_panel_label(ax, "e", x=-0.055, y=1.10)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import v1_analysis

    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default=v1_analysis.DEFAULT_SCOPE)
    parser.add_argument("--root", type=Path, default=Path.home() / "projects/revision")
    parser.add_argument("--analysis-dir", type=Path, default=None)
    parser.add_argument("--generated-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    global ROOT, ANALYSIS, GENERATED, OUTPUT
    ROOT = args.root
    v1_analysis.PROJECT = ROOT
    default_analysis = v1_analysis.results_root(args.scope) / "nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
    ANALYSIS = args.analysis_dir or default_analysis
    GENERATED = args.generated_dir or ANALYSIS / "generated_nonholdout_norm"
    OUTPUT = args.out_dir or (v1_analysis.results_root(args.scope) / "figures")
    v1_analysis.assert_v1_path(ANALYSIS, "analysis_dir")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    data = load_plot_data()
    if len(data) != 15:
        raise RuntimeError(f"Expected 15 subject-ROI rows, found {len(data)}")
    result = pearsonr(
        data["true_animal_minus_human_t_session_z"],
        data["animal_person_ratio"],
    )

    width_in = FIGURE_WIDTH_MM / 25.4
    height_in = FIGURE_HEIGHT_MM / 25.4
    fig = plt.figure(figsize=(width_in, height_in))

    def axes_inches(left, bottom, width, height):
        return fig.add_axes(
            [
                left / width_in,
                bottom / height_in,
                width / width_in,
                height / height_in,
            ]
        )

    ax_a = axes_inches(0.42, 3.89, 6.41, 1.36)
    ax_b = axes_inches(0.42, 2.12, 2.95, 1.48)
    ax_c = axes_inches(3.88, 2.12, 2.95, 1.48)
    ax_d = axes_inches(0.42, 0.25, 2.95, 1.48)
    ax_e = axes_inches(3.88, 0.25, 2.95, 1.48)

    panel_a, panel_a_box = load_paper_panel_a()
    ax_a.imshow(np.asarray(panel_a), interpolation="lanczos")
    ax_a.axis("off")
    draw_image_panel(ax_b, "OFA", "b")
    draw_image_panel(ax_c, "FFA1", "c")
    draw_image_panel(ax_d, "FFA2", "d")
    draw_scatter(ax_e, data, result.statistic, result.pvalue)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_path = OUTPUT / "fig5_panel_e_data.csv"
    data.to_csv(source_path, index=False)
    metadata = {
        "figure": "Fig. 5",
        "subjects": [subject for _, subject in SUBJECTS],
        "rois": list(ROIS),
        "panel_e_x": "session-z fMRI t statistic (animal - person)",
        "panel_e_y": "(animal_face - human_face) / (animal_face + human_face)",
        "n_points": len(data),
        "pearson_r": float(result.statistic),
        "pearson_p": float(result.pvalue),
        "counts_source": str(
            ANALYSIS / "generated_preference_counts.csv"
        ),
        "truth_source": str(ANALYSIS / "subject_roi_summary.csv"),
        "generated_image_source": str(GENERATED),
        "panel_a_source": str(ORIGINAL_PANEL_A),
        "panel_a_crop_px": list(panel_a_box),
        "panel_a_text_changes": [
            "NeuroGen -> NeuroGen framework",
            "Encoding model -> Linear ensemble",
            "Added 8 NSD sources · 560 LAION pairs",
            "Subject's regional response -> LAION subject's regional response",
        ],
        "image_processing": (
            "Panel a is cropped from the provided paper figure and only "
            "the listed text areas are replaced. Top-10 source images are "
            "uniformly resized by ImageOps.fit; no contrast or color edits."
        ),
        "panel_alignment": (
            "available" if PANEL_ALIGNMENT_AVAILABLE else "unavailable"
        ),
    }
    (OUTPUT / "fig5_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    fig.canvas.draw()
    base = OUTPUT / "fig5"
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_b, ax_c, ax_d, ax_e],
        panel_ids=["b", "c", "d", "e"],
        row_groups=[["b", "c"], ["d", "e"]],
        column_groups=[["b", "d"], ["c", "e"]],
        json_out=str(base) + ".alignment-layout.json",
        overlay_svg=str(base) + ".alignment.svg",
        strict=True,
    )
    fig.savefig(base.with_suffix(".svg"), dpi=300)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    fig.savefig(base.with_suffix(".tiff"), dpi=600)
    plt.close(fig)
    print(f"saved Fig. 5 -> {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
