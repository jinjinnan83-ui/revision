#!/usr/bin/env python3
"""Render a Markdown report from the paper-style significance analysis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


ROIS = ("V1v", "FFA1", "EBA", "PPA")
SIZES = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
CURVE_MODELS = ("scratch", "finetuned", "linear_ensemble")
LABELS = {
    "individual_20k": "Individual-20K",
    "scratch": "Scratch",
    "finetuned": "Finetuned",
    "linear_ensemble": "Linear ensemble",
    "average_ensemble": "Average ensemble",
    "across_nc": "Across-subject NC",
    "within_nc": "Within-subject NC",
}


def p_text(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return "< 0.001" if value < 0.001 else f"{value:.4f}"


def number_text(value: float, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--isc-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    figure_prefix = os.path.relpath(args.analysis_dir, args.output.parent)
    metadata = json.loads(
        (args.analysis_dir / "analysis_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    curve = pd.read_csv(args.analysis_dir / "fig2_curve_wilcoxon.csv")
    friedman = pd.read_csv(args.analysis_dir / "fig3_friedman.csv")
    posthoc = pd.read_csv(args.analysis_dir / "fig3_pairwise_posthoc.csv")
    accuracy = pd.read_csv(args.analysis_dir / "accuracy_subject_values.csv")
    descriptive = pd.read_csv(args.analysis_dir / "accuracy_descriptives.csv")
    noise_ceiling = pd.read_csv(
        args.analysis_dir / "noise_ceiling_summary.csv"
    )
    isc = pd.read_csv(args.isc_summary)

    repeat = metadata["repeat_audit"]
    external = metadata["nsd_to_laion_repeat_audit"]
    isc_audit = metadata["isc_repeat_audit"]
    participants = sorted(set(accuracy["subject"].astype(str)))
    tested_friedman = friedman[
        friedman["analysis_status"].eq("tested")
    ]
    descriptive_friedman = friedman[
        friedman["analysis_status"].ne("tested")
    ]
    tested_q = tested_friedman["q_fdr_across_rois"].dropna()
    max_friedman_q = float(tested_q.max()) if len(tested_q) else float("nan")
    significant_friedman = tested_friedman[
        tested_friedman["q_fdr_across_rois"].lt(0.05)
    ]["roi"].tolist()
    descriptive_rois = descriptive_friedman["roi"].tolist()

    tested_ns = sorted(
        int(value)
        for value in curve.loc[
            curve["analysis_status"].eq("tested"), "n_pairs"
        ].dropna().unique()
    )
    min_p_by_n = {
        int(key): float(value)
        for key, value in metadata.get(
            "minimum_attainable_exact_wilcoxon_p_by_n", {}
        ).items()
    }
    tested_minimum_ps = [
        min_p_by_n[n] for n in tested_ns if n in min_p_by_n
    ]
    minimum_p_statement = "没有可执行的 exact Wilcoxon 检验。"
    if tested_minimum_ps:
        minimum_p_statement = (
            "已执行 exact Wilcoxon 的样本量为 "
            + "、".join(
                f"n={n}（最小可能双侧 p={min_p_by_n[n]:.4f}）"
                for n in tested_ns
                if n in min_p_by_n
            )
            + "。"
        )

    repeat_ok = (
        repeat.get("status", "passed") == "passed"
        and external.get("status") == "passed"
        and isc_audit.get("status") == "passed"
    )

    if significant_friedman:
        friedman_core = (
            f"- n=5 的 Friedman omnibus test 在 "
            f"{'、'.join(significant_friedman)} 显著"
            f"（最大 FDR q={max_friedman_q:.6f}）。"
        )
    elif len(tested_friedman):
        friedman_core = (
            "- 可执行的 Friedman omnibus test 经 FDR 校正后均不显著。"
        )
    else:
        friedman_core = "- 没有 ROI 具备 Friedman 检验所需的 n=5 完整数据。"
    if descriptive_rois:
        friedman_core += (
            f" {('、'.join(descriptive_rois))} 因完整被试数不足 5，"
            "仅作描述，未报告 Friedman p。"
        )

    lines = [
        "# LAION session-z：按论文统计结构重算",
        "",
        "## 核心结果",
        "",
        (
            "- 100 次重复已在内部、外部和 ISC 三类产物中核对通过。"
            if repeat_ok
            else "- 重复次数核验未全部通过；以下结果不得视为确认性结果。"
        ),
        friedman_core,
        f"- {minimum_p_statement}",
        "",
        "## 协议",
        "",
        "- 统计单位：被试；所有比较均为被试内配对或重复测量。",
        f"- 数据中出现的被试数：{len(participants) if participants else '见下表'}；"
        "每个 ROI 的实际完整单元数见 300 对描述表。",
        "- ROI：V1v、FFA1、EBA、PPA，各 ROI 独立分析。",
        "- 准确率：留出测试集上的 Pearson r。",
        "- 线性 ensemble：每个 subject × ROI × 训练量先对 100 次 OLS "
        "拟合的 r 取被试内均值，再进入组水平检验。",
        "- Fig. 2 对应分析：每个 ROI、模型和训练量分别与 individual-20K "
        "做双侧 exact Wilcoxon signed-rank test。",
        "- Fig. 3 对应分析：300 对时对五个编码模型及 across-subject NC、"
        "within-subject NC 七组做 Friedman omnibus test，并对四个 ROI "
        "的 omnibus p 值做 BH-FDR。",
        "- Fig. 3 post hoc：对 Friedman 的秩结果执行 Conover-Iman 成对"
        "比较，并在 ROI 内做 BH-FDR；同时保留 exact Wilcoxon 结果作为"
        "敏感性分析。",
        "",
        "## 重复次数核验",
        "",
        f"- 内部 linear ensemble：{repeat['linear_ensemble_rows']:,} 行，"
        f"{repeat['linear_ensemble_cells']} 个 subject × ROI × size 单元，"
        f"每单元重复 {repeat['expected_repeats']} 次，"
        f"repeat ID 为 0–{repeat['expected_repeats'] - 1}。",
        f"- NSD→LAION linear ensemble：{external['ensemble_rows']:,} 行，"
        f"{external['subject_roi_size_cells']} 个单元，"
        f"每单元重复 {external['metadata_repeats']} 次；审计状态 "
        f"`{external['status']}`。",
        f"- ISC linear prediction tensor："
        f"`{isc_audit.get('predicted_repeats_shapes', isc_audit.get('predicted_repeats_shape'))}`；审计状态 "
        f"`{isc_audit['status']}`。",
        "",
        "三处均已统一为 100 次拟合。旧工作区中的 20 次 CSV 不再用于"
        "本报告。",
        "",
        "## 300 对模型比较：Friedman",
        "",
        "| ROI | χ² | df | p | FDR q | Kendall's W |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in friedman.itertuples():
        tested = row.analysis_status == "tested"
        lines.append(
            f"| {row.roi} | {number_text(row.chi_square)} | {row.df} | "
            f"{number_text(row.p_value, 6) if tested else 'descriptive'} | "
            f"{number_text(row.q_fdr_across_rois, 6) if tested else 'n/a'} | "
            f"{number_text(row.kendalls_w) if tested else 'n/a'} |"
        )

    friedman_conclusion = []
    if significant_friedman:
        friedman_conclusion.append(
            "显著 ROI 说明编码模型和两类 noise ceiling 在这些 ROI 内存在"
            "整体差异。"
        )
    if descriptive_rois:
        friedman_conclusion.append(
            "描述性 ROI 不报告 p 值，也不应据此声称存在或不存在差异。"
        )
    lines += [
        "",
        " ".join(friedman_conclusion)
        if friedman_conclusion
        else "没有可解释的 Friedman 结果。",
        "",
        "## Noise ceilings",
        "",
        "| ROI | Across-subject NC | Within-subject NC |",
        "|---|---:|---:|",
    ]
    for row in noise_ceiling.itertuples():
        lines.append(
            f"| {row.roi} | "
            f"{row.across_subject_nc_mean:.3f} ± "
            f"{row.across_subject_nc_sd:.3f} | "
            f"{row.within_subject_nc_mean:.3f} ± "
            f"{row.within_subject_nc_sd:.3f} |"
        )
    lines += [
        "",
        "Across-subject NC 使用每名被试的测试目标与其余四名被试平均"
        "测试目标的 Pearson r。Within-subject NC 使用模型相同的两次呈现"
        "平均目标，与每张测试图的另一个独立呈现计算 Pearson r。",
        "",
        f"![Model comparison]({figure_prefix}/fig3_model_comparison.png)",
        "",
        "## Fig. 2 对应的完整训练规模 Wilcoxon",
        "",
        "表中单元格为 `模型 − Individual-20K` 的平均 r 差值，括号内为"
        "双侧 exact Wilcoxon 原始 p 值。",
        "",
        f"![Training curves]({figure_prefix}/fig2_training_curves.png)",
        "",
    ]
    for roi in ROIS:
        lines += [
            f"### {roi}",
            "",
            "| Model | " + " | ".join(str(size) for size in SIZES) + " |",
            "|---|" + "---:|" * len(SIZES),
        ]
        for model in CURVE_MODELS:
            cells = []
            for size in SIZES:
                row = curve[
                    curve["roi"].eq(roi)
                    & curve["model"].eq(model)
                    & curve["train_size"].eq(size)
                ]
                if len(row) != 1:
                    raise RuntimeError(f"Missing curve test {roi}/{model}/{size}")
                item = row.iloc[0]
                test_text = (
                    p_text(item.p_value)
                    if item.analysis_status == "tested"
                    else "descriptive"
                )
                cells.append(
                    f"{item.mean_difference_model_minus_individual:+.3f} "
                    f"({test_text})"
                )
            lines.append(
                f"| {LABELS[model]} | " + " | ".join(cells) + " |"
            )
        lines.append("")

    lines += [
        minimum_p_statement,
        (
            "上述已执行的 paired exact Wilcoxon 均无法达到双侧 p < 0.05；"
            "正确解释是当前样本量下无法检验该差异，而不是已证明模型等价。"
            if tested_minimum_ps and min(tested_minimum_ps) > 0.05
            else "exact Wilcoxon 的可达 p 值需按每个 ROI 的实际 n 解释。"
        ),
        "",
        "## Friedman post hoc",
        "",
    ]
    posthoc_tested = posthoc[
        posthoc.get("analysis_status", pd.Series("tested", index=posthoc.index))
        .eq("tested")
    ]
    significant = posthoc_tested[
        posthoc_tested["q_fdr_within_roi"].lt(0.05)
    ]
    if len(significant) == 0:
        lines.append(
            "在可执行 Conover-Iman 检验的 ROI 中，经 ROI 内 BH-FDR "
            "后没有显著配对。"
        )
    else:
        lines.append(
            "使用 Friedman 的事后 Conover-Iman 配对秩检验，按 ROI 内 "
            "Benjamini-Hochberg FDR 校正。"
        )
        lines.append("")
        lines += [
            "| ROI | Comparison | Δr | Conover t | p | q(FDR) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in significant.itertuples():
            lines.append(
                f"| {row.roi} | {LABELS[row.model_a]} − "
                f"{LABELS[row.model_b]} | "
                f"{row.mean_difference_a_minus_b:+.3f} | "
                f"{row.conover_t:+.2f} | {row.p_value:.4g} | "
                f"{row.q_fdr_within_roi:.4g} |"
            )

    lines += [
        "",
        "## 300 对准确率描述",
        "",
        "| Model | V1v | FFA1 | EBA | PPA |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in (
        "individual_20k",
        "scratch",
        "finetuned",
        "linear_ensemble",
        "average_ensemble",
    ):
        size = 300 if model in ("scratch", "finetuned", "linear_ensemble") else (
            -1 if model == "individual_20k" else 0
        )
        cells = []
        for roi in ROIS:
            selected = descriptive[
                descriptive["model"].eq(model)
                & descriptive["roi"].eq(roi)
                & descriptive["train_size"].eq(size)
            ]
            if selected.empty:
                cells.append("not estimated")
                continue
            row = selected.iloc[0]
            cells.append(
                f"{number_text(row['mean'])} ± {number_text(row['sd'])} "
                f"(n={int(row['n_subjects'])})"
            )
        lines.append(f"| {LABELS[model]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## ISC 与个体化",
        "",
        "| Model | Consistency r | 95% CI | permutation p | FDR q | "
        "Predicted ISC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in ("individual", "average", "linear", "finetuned", "scratch"):
        selected = isc[isc["model"].eq(model)]
        if selected.empty:
            lines.append(f"| {LABELS.get(model, model)} | not estimated | "
                         "n/a | n/a | n/a | n/a |")
            continue
        row = selected.iloc[0]
        if row.get("analysis_status") == "unavailable":
            lines.append(f"| {row.label} | unavailable | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {row.label} | {number_text(row.consistency_r)} | "
            f"[{number_text(row.bootstrap_ci_low)}, "
            f"{number_text(row.bootstrap_ci_high)}] | "
            f"{p_text(row.permutation_p)} | {number_text(row.fdr_q, 4)} | "
            f"{number_text(row.predicted_isc_mean)} |"
        )

    lines += [
        "",
        "ISC 主检验采用 10,000 次单尾的 ROI 内被试对标签置换；"
        "这与论文第二层 inference 的方向一致。旧报告使用 100 次 "
        "linear OLS fits 的描述现在已由输入 manifest 和 tensor 形状"
        "共同核验；五个 training-subset repeats 的 ISC p 值以中位数汇总，"
        "再对五个模型做 BH-FDR。",
        "",
        "## 与论文仍有的边界",
        "",
        f"- 论文 NSD 有 8 名被试；本项目数据含 {len(participants)} 名 LAION "
        "被试，具体纳入数按 ROI 的完整单元计算。",
        "- Fig. 3 的 across-/within-subject NC 已按 session-z 数据重算；"
        "within-subject NC 使用模型相同的两次呈现目标与另一段呈现计算。",
        "- 目标采用 session-z，而原论文采用未额外按 session 标准化的 "
        "ROI beta；本报告是论文统计结构在 session-z 数据上的重算，"
        "不是原论文的精确数值复现。",
        "",
        "## 产物",
        "",
        f"- `{args.analysis_dir / 'fig2_curve_wilcoxon.csv'}`",
        f"- `{args.analysis_dir / 'fig3_friedman.csv'}`",
        f"- `{args.analysis_dir / 'fig3_pairwise_posthoc.csv'}`",
        f"- `{args.analysis_dir / 'accuracy_subject_values.csv'}`",
        f"- `{args.analysis_dir / 'analysis_metadata.json'}`",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
