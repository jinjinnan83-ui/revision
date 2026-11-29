# 少数据个体化视觉编码复现研究

[English](README.md) · **简体中文**

本研究是对 Gu、Jamison、Sabuncu 和 Kuceyeski（2022）少数据视觉编码框架的 re:vision 复现。我们考察能否借助其他被试的视觉编码模型，仅用目标被试的 300 次图像–反应呈现训练线性集成，在接近全量个体模型预测准确率的同时保留被试间差异。

**复现作者** Jinnan Jin、Zonglei Zhen

**原始研究** [论文](https://doi.org/10.1038/s42003-022-04347-z) · [原作者代码](https://github.com/zijin-gu/linear-ensemble)

## 研究范围

| 分析 | 范围 |
| --- | --- |
| NSD 直接复现 | 8 名被试、4 个视觉 ROI（V1v、FFA1、EBA、PPA），比较 Individual、Scratch、Fine-tuned、Linear Ensemble 和 Average Ensemble。 |
| LAION-fMRI 框架复现 | 使用独立的 7T 数据（5 名被试）和冻结的会话归一化响应，评估同样的五类模型。 |
| NSD→LAION 扩展 | 用 NSD 来源编码器检验 7T→7T 迁移，并在 LAION-fMRI 的三个面孔 ROI 上评估 BigGAN 生成图像体现的面孔偏好。 |

在 300 次呈现的基准点，Linear Ensemble 和全量 Individual 的四 ROI 平均预测相关分别为 **NSD 0.517 和 0.514**、**LAION-fMRI 0.539 和 0.530**。研究分别评估预测准确率与被试间差异的保留程度。跨数据集迁移和面孔偏好分析是对原始设计的扩展。

## 代码与复现

主训练协议为 **AdamW**、批量大小 **32**、梯度累积 **1**、学习率 **1e-4**。

| 入口 | 内容 |
| --- | --- |
| [项目说明](papers/personalized-visual-encoding/README.zh-CN.md) | 环境、数据准备、训练协议和运行顺序。 |
| [数据预处理](papers/personalized-visual-encoding/code/mycode/data_prep) | NSD 划分与 ROI 响应、LAION 冻结体素支持集、会话归一化与审计。 |
| [训练与分析](papers/personalized-visual-encoding/code/mycode/experiments) | 个体和少数据模型、集成拟合、准确率与 ISC 分析、迁移和绘图。 |
| [BigGAN 流程](papers/personalized-visual-encoding/code/mycode/biggan) | 类别排序与激活引导的图像合成。 |
| [图表、输入与运行溯源](papers/personalized-visual-encoding/ARTIFACTS.zh-CN.md) | 图表与脚本对应关系、所需产物和训练快照位置。 |

仓库包含源代码和运行快照。精确复现数值需要产物指南中列出的冻结划分、响应数组、模型检查点和预测导出文件。原始数据可从 [NSD](https://naturalscenesdataset.org/) 和 [LAION-fMRI](https://laion-fmri.hebartlab.com/data_access.html) 获取。
