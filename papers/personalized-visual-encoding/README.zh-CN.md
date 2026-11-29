# 少数据个体化视觉编码复现

[English](README.md) · **简体中文**

本项目检验由来源被试模型组成的线性集成，能否在目标被试只有 300 次图像–反应呈现时接近全量个体编码器的预测准确率，并保留被试间差异。

| 项目 | 内容 |
| --- | --- |
| 原始研究 | Gu、Jamison、Sabuncu 和 Kuceyeski（2022），*Communications Biology*，5，1382 |
| 原始材料 | [论文](https://doi.org/10.1038/s42003-022-04347-z) · [原作者实现](https://github.com/zijin-gu/linear-ensemble) |
| 复现作者 | Jinnan Jin、Zonglei Zhen |
| 联系方式 | [jinjinnan1@outlook.com](mailto:jinjinnan1@outlook.com) |
| 项目状态 | 主要分析已完成。本仓库提供报告所用代码和运行快照。 |
| 数据集 | [Natural Scenes Dataset（NSD）](https://naturalscenesdataset.org/) · [LAION-fMRI](https://laion-fmri.hebartlab.com/data_access.html) |

## 复现范围与协议

- **NSD 直接复现。** 纳入 8 名被试和 4 个 ROI（V1v、FFA1、EBA、PPA），以原始 ROI 平均 beta 为响应。比较 Individual、Scratch、Fine-tuned、Linear Ensemble 和 Average Ensemble。按图像身份划分数据，同一图像的重复训练呈现分别保留。
- **LAION-fMRI 框架检验。** 纳入 5 名被试、相同的 4 个主 ROI 标签和 1,492 张共享测试图像。在 Allrep NC ≥ 20 的固定体素支持集上，使用训练池估计会话归一化参数。主支持集以全试次有限值为筛选条件，`pool_nc20` 核验在固定 Allrep 噪声上限下比较有限值筛选范围的影响。
- **主训练协议。** 使用 ResNet-50 和 AdamW（学习率 `1e-4`、权重衰减 `0.01`、批量大小 32、梯度累积 1）。NSD Scratch 复用相同协议和划分的运行。Linear Ensemble 对冻结来源模型的预测做普通最小二乘拟合，Average Ensemble 无需目标被试数据拟合。
- **扩展分析。** NSD→LAION 检验 7T→7T 跨数据集迁移。面孔偏好分析使用 NSD 训练的编码器、LAION 面孔 ROI 拟合和冻结的 BigGAN-deep-256。本研究的覆盖范围未包括原文的 3T NeuroGen 对照及 re:vision 官方泛化划分。
- **评价指标。** 准确率为留出测试集的 Pearson 相关。主要模型比较和等效性推断以被试为统计单位。Linear 的准确率汇总 100 次 OLS 拟合。主要单次拟合 ISC 图中，Scratch 和 Fine-tuned 取第一组匹配子集（`20261124`），Linear 取第 0 次拟合。各统计脚本采用对应的汇总方式和检验族。

原研究报告 300 次呈现的 Linear Ensemble 准确率接近全量 NSD 基线。复现中，两者四 ROI 均值在 NSD 分别为 0.517 和 0.514，在 LAION-fMRI 分别为 0.539 和 0.530。LAION 的配对均值差为 +0.0088（90% CI −0.0044 至 +0.0221，±0.03 界限下 TOST p = 0.0136）。准确率等效性和个体差异保留分别评估。被试数较少限制推断，响应构造和采集差异也限制跨数据集的绝对值比较。

## 环境配置

从本项目目录运行以下命令。使用 Python 3.11 或 3.12，安装分析依赖。训练前安装与系统 CUDA 兼容的 PyTorch 和 torchvision。如需 BigGAN，可在独立环境安装可选依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/zijin-gu/linear-ensemble.git code/source_code
git -C code/source_code checkout 6031f754
export PYTHONPATH="$PWD/code/mycode:$PWD/code/mycode/experiments"
```

编码器训练和图像合成需要 CUDA。LAION 与面孔流程的启动脚本原为双 GPU Linux 环境编写，项目目录为 `~/projects/revision`，Python 路径为 `~/pytorch/bin/python`。部分预处理脚本使用机构存储的默认路径。运行前按自己的环境配置相应路径。耗时取决于硬件、早停情况和重跑的训练范围。

## 运行顺序

| 报告模块 | 脚本和所需输入 |
| --- | --- |
| NSD 数据准备 | [预处理](code/mycode/data_prep/prepare_nsd_author_format.py)、[特征提取](code/mycode/data_prep/extract_nsd_resnet_features.py)和[划分核验](code/mycode/experiments/audit_nsd_protocol.py)。从官方 NSD 获取刺激图像、单试次 beta 和 ROI 定义。 |
| LAION 数据准备 | [冻结数据与审计](code/mycode/data_prep/run_laion_voxelz_v1.sh)。主 ROI（`main`）和面孔 ROI（`face`）分别使用对应的有效单元表和冻结清单。主训练入口读取 `data/laion_voxelz_v1/main`。 |
| NSD 训练与集成 | [Individual 来源模型](code/mycode/experiments/train_nsd_individual_source.py)、[少数据模型](code/mycode/experiments/train_nsd_small_data_paper.py)和 [Linear/Average](code/mycode/experiments/run_nsd_ensemble_raw.py)。训练 Individual 时显式传入 `--optimizer adamw --accum 1` 与新输出目录，下游使用该运行的检查点。 |
| LAION 训练与集成 | [正式 AdamW 启动脚本](code/mycode/experiments/run_laion_v1_adamw_accum1.sh)。在 `results/laion_voxelz_v1` 下指定新目录，脚本会保存训练代码快照和运行清单。 |
| 准确率、ISC 和主图 | [LAION 统计](code/mycode/experiments/compute_laion_adamw_accum1_stats.py)、[单次拟合 ISC](code/mycode/experiments/compute_single_fit_isc.py)、[最终推断](code/mycode/experiments/finalize_replication_statistics.py)及[图 1–4 对照](ARTIFACTS.zh-CN.md#图表与统计)。 |
| NSD→LAION 迁移 | [迁移拟合](code/mycode/experiments/nsd_to_laion_ensemble_v1.py)、[300 次呈现 ISC](code/mycode/experiments/analyze_transfer_300_isc.py)、[自然图与 OOD 对照](code/mycode/experiments/analyze_laion_natural_vs_ood.py)。输入为重训的 NSD 检查点和冻结的 LAION 目标响应。 |
| Figure 5 | [面孔模型训练、迁移和生成](code/mycode/experiments/run_face_adamw_accum1.sh)、[人工核验标签分析](code/mycode/experiments/analyze_fig5_reviewed_labels.py)及[组图](code/mycode/experiments/plot_fig5_reviewed.py)。精确重算需要报告所用的核验标签和生成图像。 |

以下以 NSD 来源编码器训练为例，路径可按实际安装位置调整。

```bash
python code/mycode/experiments/train_nsd_individual_source.py \
  --subjects 1 2 3 4 5 6 7 8 --rois V1v FFA1 EBA PPA \
  --optimizer adamw --accum 1 --gpu 0 \
  --source-dir "$PWD/code/source_code" \
  --prepared-dir "$PWD/data/nsd_preprocessed/nsddata" \
  --features-dir "$PWD/data/nsd_preprocessed/features" \
  --output-dir "$PWD/results/nsd_individual20k_adamw_accum1_20261123"
```

统计与制图脚本所需目录见[产物与运行溯源指南](ARTIFACTS.zh-CN.md)。原始数据、处理后的 fMRI 数据、检查点、生成图像和人工核验标签均需另行取得。仓库提供代码及文档，精确数值复现依赖相应冻结产物。

AI 工具用于辅助报告排版、制图和编写部分代码。
