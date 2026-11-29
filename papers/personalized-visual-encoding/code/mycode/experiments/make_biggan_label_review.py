#!/usr/bin/env python3
"""Build Figure 5-style BigGAN review sheets and a manual-label template."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("OFA", "FFA1", "FFA2")

IMAGE_SIZE = 180
CELL_GAP = 8
ROW_BLOCK_GAP = 10
FOOTER_HEIGHT = 46
ROW_LABEL_WIDTH = 78
PANEL_MARGIN = 18
PANEL_HEADER_HEIGHT = 58
BACKGROUND = (255, 255, 255)
TEXT = (24, 24, 24)
MUTED = (94, 94, 94)
GRID = (196, 196, 196)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    shortened = text
    while shortened and draw.textlength(shortened + "…", font=font) > max_width:
        shortened = shortened[:-1]
    return shortened.rstrip() + "…"


def _load_summary(generated_dir: Path, subject: str, roi: str) -> pd.DataFrame:
    task_dir = generated_dir / f"{subject}_{roi}"
    summary_path = task_dir / "generation_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    frame = pd.read_csv(summary_path)
    required = {"rank", "class_id", "class_name"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{summary_path}: missing columns {sorted(required - set(frame.columns))}")
    frame = frame.sort_values("rank").reset_index(drop=True)
    if len(frame) != 10 or frame["rank"].tolist() != list(range(1, 11)):
        raise RuntimeError(f"{summary_path}: expected ranks 1-10")
    if frame["class_id"].duplicated().any():
        raise RuntimeError(f"{summary_path}: duplicate ImageNet classes")
    image_paths = [
        task_dir / f"rank_{int(rank):02d}_class_{int(class_id):04d}" / "best_image.png"
        for rank, class_id in frame[["rank", "class_id"]].itertuples(index=False)
    ]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{summary_path}: missing images {missing}")
    frame["image_path"] = image_paths
    return frame


def _build_panel(
    generated_dir: Path,
    roi: str,
    panel_letter: str,
) -> Image.Image:
    rows = {
        subject: _load_summary(generated_dir, subject, roi)
        for subject in SUBJECTS
    }
    width = (
        PANEL_MARGIN * 2
        + ROW_LABEL_WIDTH
        + 10 * IMAGE_SIZE
        + 9 * CELL_GAP
    )
    height = (
        PANEL_MARGIN * 2
        + PANEL_HEADER_HEIGHT
        + len(SUBJECTS) * (IMAGE_SIZE + FOOTER_HEIGHT)
        + (len(SUBJECTS) - 1) * ROW_BLOCK_GAP
    )
    panel = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(panel)

    title_font = _font(28, bold=True)
    row_font = _font(17, bold=True)
    rank_font = _font(16, bold=True)
    class_font = _font(13)

    draw.text(
        (PANEL_MARGIN, PANEL_MARGIN - 2),
        f"{panel_letter}    {roi} top-10 synthetic images",
        fill=TEXT,
        font=title_font,
    )

    grid_x = PANEL_MARGIN + ROW_LABEL_WIDTH
    grid_y = PANEL_MARGIN + PANEL_HEADER_HEIGHT
    for row_index, subject in enumerate(SUBJECTS):
        y = grid_y + row_index * (IMAGE_SIZE + FOOTER_HEIGHT + ROW_BLOCK_GAP)
        row_label = subject.replace("sub-", "S")
        label_box = draw.textbbox((0, 0), row_label, font=row_font)
        label_width = label_box[2] - label_box[0]
        label_height = label_box[3] - label_box[1]
        draw.text(
            (
                PANEL_MARGIN + ROW_LABEL_WIDTH - label_width - 12,
                y + IMAGE_SIZE // 2 - label_height // 2,
            ),
            row_label,
            fill=TEXT,
            font=row_font,
        )

        frame = rows[subject]
        for col_index, row in enumerate(frame.itertuples(index=False)):
            x = grid_x + col_index * (IMAGE_SIZE + CELL_GAP)
            with Image.open(row.image_path) as source:
                image = source.convert("RGB")
                if image.width != image.height:
                    raise RuntimeError(f"{row.image_path}: expected square image")
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
            panel.paste(image, (x, y))
            draw.rectangle(
                (x, y, x + IMAGE_SIZE, y + IMAGE_SIZE),
                outline=GRID,
                width=2,
            )
            footer_y = y + IMAGE_SIZE
            draw.rectangle(
                (x, footer_y, x + IMAGE_SIZE, footer_y + FOOTER_HEIGHT),
                fill=(248, 248, 248),
                outline=GRID,
                width=1,
            )
            draw.text(
                (x + 7, footer_y + 3),
                f"R{int(row.rank):02d} · ID {int(row.class_id):04d}",
                fill=TEXT,
                font=rank_font,
            )
            class_name = _fit_text(
                draw,
                str(row.class_name),
                class_font,
                IMAGE_SIZE - 14,
            )
            draw.text(
                (x + 7, footer_y + 24),
                class_name,
                fill=MUTED,
                font=class_font,
            )

    return panel


def _compose_paper_layout(
    panels: dict[str, Image.Image],
    output_path: Path,
) -> None:
    top_gap = 34
    panel_gap = 30
    outer = 30
    panel_width = max(image.width for image in panels.values())
    panel_height = max(image.height for image in panels.values())
    canvas_width = outer * 2 + panel_width * 2 + panel_gap
    canvas_height = outer * 2 + top_gap + panel_height * 2 + panel_gap
    canvas = Image.new("RGB", (canvas_width, canvas_height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    heading_font = _font(30, bold=True)
    body_font = _font(22)
    body_bold = _font(22, bold=True)
    draw.text(
        (outer, 22),
        "Figure 5-style generated-image labeling layout",
        fill=TEXT,
        font=heading_font,
    )
    y = outer + top_gap
    positions = {
        "OFA": (outer, y),
        "FFA1": (outer + panel_width + panel_gap, y),
        "FFA2": (outer, y + panel_height + panel_gap),
    }
    for roi, (x, panel_y) in positions.items():
        canvas.paste(panels[roi], (x, panel_y))

    guide_x = outer + panel_width + panel_gap
    guide_y = y + panel_height + panel_gap
    guide_width = panel_width
    guide_height = panel_height
    draw.rectangle(
        (guide_x, guide_y, guide_x + guide_width, guide_y + guide_height),
        outline=GRID,
        width=3,
    )
    draw.text(
        (guide_x + 28, guide_y + 26),
        "e    Manual-labeling guide",
        fill=TEXT,
        font=heading_font,
    )
    guide_lines = (
        ("A", "animal_face", "Clearly visible real or generated animal face"),
        ("H", "human_face", "Clearly visible real or generated human face"),
        ("O", "other_or_mixed", "No clear face, or both categories are comparably prominent"),
    )
    line_y = guide_y + 90
    for code, value, explanation in guide_lines:
        draw.text(
            (guide_x + 34, line_y),
            f"{code}  →  {value}",
            fill=TEXT,
            font=body_bold,
        )
        draw.text(
            (guide_x + 300, line_y),
            explanation,
            fill=MUTED,
            font=body_font,
        )
        line_y += 56
    draw.text(
        (guide_x + 34, line_y + 20),
        "Fill the label column in the CSV using the full value shown at left.",
        fill=TEXT,
        font=body_font,
    )
    draw.text(
        (guide_x + 34, line_y + 56),
        "Use subject + ROI + rank + class_id from the CSV; do not infer labels from class names.",
        fill=TEXT,
        font=body_font,
    )
    draw.text(
        (guide_x + 34, line_y + 106),
        "Thumbnail footer: R = rank, ID = ImageNet class ID.",
        fill=MUTED,
        font=body_font,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def _write_label_template(
    generated_dir: Path,
    output_path: Path,
) -> pd.DataFrame:
    rows = []
    for roi in ROIS:
        for subject in SUBJECTS:
            frame = _load_summary(generated_dir, subject, roi)
            for row in frame.itertuples(index=False):
                relative_image = row.image_path.relative_to(generated_dir)
                rows.append(
                    {
                        "subject": subject,
                        "roi": roi,
                        "rank": int(row.rank),
                        "class_id": int(row.class_id),
                        "class_name": str(row.class_name),
                        "image_path": str(relative_image),
                        "label": "",
                        "notes": "",
                    }
                )
    template = pd.DataFrame(rows)
    if len(template) != 150:
        raise RuntimeError(f"Expected 150 images, found {len(template)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(output_path, index=False)
    return template


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    generated_dir = args.generated_dir.resolve()
    output_dir = args.output_dir.resolve()
    panel_dir = output_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    panels = {}
    panel_letters = {"OFA": "b", "FFA1": "c", "FFA2": "d"}
    for roi in ROIS:
        panel = _build_panel(
            generated_dir,
            roi,
            panel_letter=panel_letters[roi],
        )
        panels[roi] = panel
        panel_path = panel_dir / f"{roi}_label_sheet.png"
        panel.save(panel_path, format="PNG", optimize=True)

    _compose_paper_layout(
        panels,
        output_dir / "Figure5_bcd_paper_layout.png",
    )
    labels = _write_label_template(
        generated_dir,
        output_dir / "generated_face_labels.csv",
    )
    manifest = {
        "n_images": int(len(labels)),
        "n_tasks": len(ROIS) * len(SUBJECTS),
        "subjects": list(SUBJECTS),
        "rois": list(ROIS),
        "allowed_labels": ["animal_face", "human_face", "other_or_mixed"],
        "paper_layout": str(output_dir / "Figure5_bcd_paper_layout.png"),
        "panel_sheets": [
            str(panel_dir / f"{roi}_label_sheet.png")
            for roi in ROIS
        ],
        "label_template": str(output_dir / "generated_face_labels.csv"),
    }
    (output_dir / "review_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
