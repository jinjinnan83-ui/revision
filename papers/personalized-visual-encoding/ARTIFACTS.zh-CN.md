# 输入产物与运行溯源

[English](ARTIFACTS.md) · **简体中文**

以下路径均相对于论文项目目录。每次运行使用独立目录，合并产物前通过清单与检查点哈希核对来源。

| 目录 | 报告脚本所需内容 |
| --- | --- |
| `code/source_code/` | 原作者的 linear-ensemble 实现，锁定提交 `6031f754`。安装说明见[项目 README](README.zh-CN.md)。 |
| `data/nsd_preprocessed/` | NSD 的 ROI 响应、图像划分，以及 `features/` 中的逐被试刺激数组。 |
| `data/laion_voxelz_v1/main/` 和 `data/laion_voxelz_v1/face/` | 服务器训练目录。各自包含运行清单、分析单元和冻结响应数组。主分析使用 `all_nc20/main/roi_responses`。 |
| `data/laion_voxelz_v1_main/` | 本地分析镜像，包含冻结的主 ROI 响应、分析单元和噪声上限。报告统计脚本使用此布局。 |
| `results/nsd_individual20k_adamw_accum1_20261123/` | 最终 NSD 检查点、预测导出、集成产物和 300 次呈现的匹配子集输入。迁移产物在 `nsd_to_laion_transfer/`。 |
| `results/laion_voxelz_v1/main_adamw_accum1_20261123/` | LAION 训练及恢复运行的服务器目录。报告脚本从 `results/laion_voxelz_v1_adamw_accum1_20261123/` 读取同步产物。 |
| `output/adamw_accum1_results/` | 逐模型、逐被试的准确率表，以及制图输入 `final_training_figures/source/`。各随机种子的 Scratch 和 Fine-tuned 预测须与测试图像 ID 对齐。 |
| `results/face_adamw_accum1_20261123/` 和 `results/laion_face_adamw_accum1_20261123/` | Figure 5 的本地布局。前者含生成图像和人工核验标签，后者含由留出 fMRI 响应计算的面孔偏好汇总。 |

`provenance/` 包含上述 NSD 和 LAION 运行同步下来的训练代码与启动命令快照，可用于核对优化器、批量大小和累积步数。快照保留了原服务器路径和运行环境假设。LAION 启动脚本将训练脚本复制到运行目录。NSD 训练快照同时支持 Adam 和 AdamW，因此正式重训需显式传入对应参数。冻结清单和依赖所需的共享脚本沿用 `code/mycode/` 中的原文件名。

## 图表与统计

| 图表或分析 | 入口 | 相关输入或输出 |
| --- | --- | --- |
| Figure 1 | [模型概览](code/mycode/experiments/plot_encoding_methods_overview.py) | 五类编码模型的结构示意。 |
| Figures 2–3 | [主图生成](code/mycode/experiments/assemble_adamw_report_figures.py) | 学习曲线和七条件比较。使用 NSD 与 LAION 被试级表、NSD Scratch/Fine-tuned 训练 CSV、噪声上限、LAION 事后比较及 Fisher-*z* 配对检验表。 |
| Figure 4 | [ISC 制图](code/mycode/experiments/plot_isc_five_models.py) · [单次拟合 ISC](code/mycode/experiments/compute_single_fit_isc.py) | 对齐测试图像顺序的目标与预测数组。主结果使用匹配的单次拟合。 |
| Figure 5 | [人工核验标签分析](code/mycode/experiments/analyze_fig5_reviewed_labels.py) · [组图](code/mycode/experiments/plot_fig5_reviewed.py) | 需要生成图、核验标签与 Figure 5a 流程图。[结构化置换复核](code/mycode/experiments/check_fig5_within_subject_permutation.py)从 Figure 5e 源表独立重算被试内精确 ROI 置换。归档 bootstrap 的重算不在该脚本范围内。 |
| LAION 准确率与等效性 | [LAION 统计](code/mycode/experiments/compute_laion_adamw_accum1_stats.py) · [最终推断](code/mycode/experiments/finalize_replication_statistics.py) | 逐模型、逐 ROI 的结果 CSV、冻结目标、Individual 预测和 OLS 参数数组。Bootstrap 与置换需要对齐后的预测向量。 |
| 子集稳健性 | [五个匹配子集与 ISC](code/mycode/experiments/compute_isc_subset_robustness.py) | 使用种子 20261124–20261128。每次对比中 Scratch 和 Fine-tuned 共用同一个 300 次呈现的训练子集。 |

制图产物与训练检查点分开存放。语法和单元测试用于核查代码，精确数值复现还需要上表列出的冻结数据、划分清单、权重和预测导出文件。
