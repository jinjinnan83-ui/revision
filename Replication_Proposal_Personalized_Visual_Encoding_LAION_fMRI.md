# Replication Proposal

## 基于 LAION-fMRI 的小样本个体化视觉编码：线性集成复现、视觉表征比较与刺激条件化迁移

**Original study:** *Personalized visual encoding model construction with small data*  
**DOI:** [10.1038/s42003-022-04347-z](https://doi.org/10.1038/s42003-022-04347-z)  
**Replication dataset:** [LAION-fMRI](https://laion-fmri.hebartlab.com/)  
**Initiative:** [re:vision](https://re-vision-initiative.org/)  
**Document status:** Proposal draft; author information and final data-field names remain to be completed.

---

## 1. 复现团队信息

> 提交前由团队成员补全；re:vision 允许 1–3 名复现者。

| 项目 | 成员 1 | 成员 2 | 成员 3 |
|---|---|---|---|
| 姓名 | 待填写 | 待填写 | 待填写 |
| 单位 | 待填写 | 待填写 | 待填写 |
| 邮箱 | 待填写 | 待填写 | 待填写 |
| fMRI 分析经验（年） | 待填写 | 待填写 | 待填写 |
| 大型公共数据经验 | 待填写 | 待填写 | 待填写 |
| 对研究主题的熟悉度 | 待填写 | 待填写 | 待填写 |
| 对分析方法的熟悉度 | 待填写 | 待填写 | 待填写 |

## 2. 原研究作者

Zijin Gu、Keith Jamison、Mert Sabuncu、Amy Kuceyeski。

## 3. 科学领域

- Encoding models
- Cross-subject
- Brain–model alignment
- Feature selectivity

## 4. 原研究使用的数据

原研究的核心分析使用 Natural Scenes Dataset（NSD）：8 名密集采样被试，每人观看约 9,000–10,000 张不同的 COCO 自然图像，产生约 20,000–24,000 个单次呈现的 image–response pairs。作者在被试原生空间中使用单试次脑反应图，并对每个 ROI 内的体素求平均，使每张图片在每个 ROI 上对应一个区域级响应值。核心 ROI 为 V1v、FFA1、EBA 和 PPA。

每名被试的完整模型以约 20,000 个 image–response pairs 训练；小样本模型使用 10–800 对数据。测试使用所有 NSD 被试共同观看、且至少有两次测量的 766 张图片，并将两次反应平均以提高信噪比。原研究另用 6 名被试的独立 NeuroGen 3T 数据检验跨扫描仪和实验设置的泛化，但该部分无法用单一 LAION-fMRI 数据集直接等价复现。

## 5. 研究背景与意义

视觉编码模型学习“图片 → 脑反应”的映射，但为每位新被试单独训练高性能模型通常需要大量扫描数据。原研究提出 Linear Ensemble：先为参考被试建立密集采样编码模型，再用新被试少量 fMRI 数据学习如何线性组合参考模型的预测。该方法有望显著减少个体化模型的校准成本，同时保留个体差异。

LAION-fMRI 提供 5 名密集采样被试、25,052 张不同图片、1,492 张跨被试共享图片、每张图片 4–12 次重复、7T 多回波 fMRI 和广泛的视觉刺激分布。这为检验原结论能否从 NSD/COCO 泛化到更广泛的自然图像分布提供了条件。由于被试数只有 5，本项目把推断限定为每名被试内部的可重复证据，不声称得到普适的人群最佳样本量。

## 6. 拟复现的主要发现

### F1：小样本线性集成具有较高预测准确率

原研究发现，Linear Ensemble 使用数百个新被试 image–response pairs 时，预测准确率接近使用约 20,000 对数据训练的完整个体模型；在超过 100 对数据后，四个 ROI 中与完整模型的差异均未显著（Fig. 2–3）。本项目不把“差异不显著”解释为等效，而将同时估计相对性能和不确定性。

### F2：线性集成优于少样本 Scratch 和 Finetuned 模型

原研究比较了五种模型：Full individual（原称 Individual-20K）、Scratch、Finetuned、Linear Ensemble 和 Average Ensemble。Linear/Average Ensemble 通常优于 Scratch 和 Finetuned（Fig. 2–3）。

### F3：线性集成保留部分个体差异

原研究将真实脑反应的被试间相关结构与模型预测的被试间相关结构进行比较。Linear Ensemble 在准确率与个体差异保存之间取得较好平衡（Fig. 4）。

## 7. 原研究方法、结果变量与统计

原模型使用 ImageNet 预训练 ResNet-50 提取图像特征，经过全局最大池化和线性读出，预测单个 ROI 的平均反应。作者从预训练权重开始微调特征提取器。Linear Ensemble 针对每个目标被试和每个 ROI 独立拟合：

> ŷᵢ,ᵣ(x) = β₀ + Σⱼ≠ᵢ βⱼ ŷⱼ,ᵣ(x)

其中 x 为图片，r 为 ROI，ŷⱼ,ᵣ 是参考被试模型对该 ROI 的区域级预测。这里的参考输出是每个 ROI 的标量，不是体素向量。

主要结果变量为测试图片上的 Pearson 相关 r(ŷ, y)。Prediction consistency 则比较真实反应和预测反应所形成的被试间相关结构。原论文主要使用 Wilcoxon、Friedman 检验及 FDR 校正进行组水平比较；这些检验不直接沿用于只有 5 名被试的 re:vision 复现。

## 8. 使用 LAION-fMRI 的复现与扩展方案

### 8.1 数据划分与防泄漏

- 使用 5 名被试并进行 leave-one-subject-out：每轮 4 名参考被试、1 名目标被试。
- 每名参考被试用其非共享训练图片建立完整编码模型。
- 从目标被试的非共享训练图片抽取校准集；建议预注册样本量为 10、25、50、100、200、300、500 和 800 个 image–response pairs。
- 每个样本量进行多次嵌套随机抽样，使较小集合包含于较大集合，降低不同图片组成造成的波动。
- 跨被试共享图片只用于验证/测试，不进入模型拟合、超参数选择或刺激权重生成器训练。
- 测试反应在所有图片上使用相同的重复次数平均；若最低可用重复数为 4，则统一取 4 次，并预注册重复选择规则。
- 所有图像索引去重后划分，确保同一图片及其重复 trial 不跨越训练、验证和测试集合。

### 8.2 ROI 与响应变量

主分析严格对应 V1v、FFA1、EBA、PPA。若 LAION-fMRI 的正式 ROI 名称或边界与原研究不完全一致，将记录映射规则。每张图片的结果变量为 ROI 内 GLMsingle 单试次 beta 的平均值；将同时进行可靠体素筛选/不筛选敏感性分析，避免结果依赖单一预处理选择。

### 8.3 核心复现模型

1. **Full individual model**：用目标被试全部可用训练数据建立，作为充分训练参考，而不沿用“20K”名称。
2. **Scratch**：仅使用目标被试小样本数据，从同一初始化方案训练。
3. **Finetuned**：按原论文规则，以其他被试完整模型的平均读出参数初始化后微调。
4. **Linear Ensemble**：用 OLS 组合 4 个参考被试完整模型的预测。
5. **Average Ensemble**：不使用目标被试校准数据，直接平均 4 个参考模型的预测。

严格复现阶段固定 ResNet-50，并尽可能匹配原论文训练与预处理。首先确认 Full individual 模型在四个 ROI 上具有稳定、正向的测试相关；若该基线失败，不进入复杂扩展模型的主结论。

### 8.4 扩展一：视觉表征与个体化数据效率

比较 ResNet-50、CLIP 和 DINOv2 的图像表征，研究哪种表征能以更少目标被试数据达到稳定的个体化编码性能。为控制特征维度和训练方式的混杂，主比较将冻结三个特征提取器，并对所有表征使用相同的标准化、可选 PCA（维度由训练集内层交叉验证确定）以及 Ridge 读出；原论文式可训练 ResNet-50 作为单独的复现条件报告，不与冻结基础模型作未经控制的直接归因。

主要数据效率指标为学习曲线、曲线下面积以及达到 Full individual 性能 90%/95% 的最小校准量（N₉₀、N₉₅）。若 Full individual 的相关接近零，则不计算比例指标，改报绝对相关及其置信区间。

### 8.5 扩展二：刺激条件化自适应集成

原 Linear Ensemble 对某一目标被试和 ROI 使用固定权重。探索性模型检验权重是否应随图片表征变化：

> w(x) = softmax(g(φ(x)))  
> ŷᵢ,ᵣ(x) = b + Σⱼ≠ᵢ wⱼ(x) ŷⱼ,ᵣ(x)

其中 φ(x) 是冻结的 CLIP、DINOv2 或 ResNet 表征，g 是受强正则化的轻量权重生成器。第一版只使用线性投影或单隐藏层 MLP，不使用大型 Transformer；只有在轻量模型通过验证后，才探索单层多头注意力。这样将“架构创新”限定为刺激条件化的动态跨被试组合，而不是无动机地增加参数。

必须加入以下控制：固定权重 Ridge Ensemble、参数量匹配的非线性但不使用刺激表征的模型、打乱 embedding–图片对应关系的负对照，以及权重向固定均匀/线性权重收缩的正则化。所有架构和超参数只由训练/验证数据决定。

### 8.6 机制分析

“刺激内容是否调节跨被试神经相似性”作为扩展二的机制分析，而非独立确认性结论。我们将在预先定义的刺激子集或连续 embedding 空间中，比较目标被试与各参考被试的真实反应相似性是否随刺激变化，并检验模型动态权重是否预测这种变化。人工 face/body/scene 标签只用于事后解释，不作为主模型的必要输入。由于只有 5 名被试，该分析主要报告单被试效应、置换分布和跨被试方向一致性。

### 8.7 不直接复现的部分

LAION-fMRI 不能等价复现原论文的独立 NeuroGen 3T 跨扫描仪验证，也不把 NeuroGen/BigGAN 合成图像优化作为首阶段目标。它们将明确列为范围外。LAION-fMRI 内部的跨图像分布分析只能支持刺激分布泛化，不能支持跨扫描仪或跨中心泛化。

## 9. 统计计划

遵循 re:vision 官方要求，确认性统计以**单被试置换检验**为主，不把 5 名被试作为常规组水平推断样本，也不把图片、ROI 或被试对伪装成独立被试。

- **预测准确率：**每名被试、每个 ROI、每个模型计算 held-out Pearson r，并报告 Fisher z 变换值、bootstrap 区间及噪声上限归一化结果。
- **模型比较：**在单个被试内对测试图片做成对置换；交换两个模型的逐图片预测误差/贡献标签，或采用适用于相关系数差异的置换方案，至少 10,000 次。跨 ROI/样本量/模型比较使用 FDR 控制。
- **少样本稳定性：**对每个样本量 n 重复抽样并报告中位数、范围和完整分布。随机抽样重复仅用于估计稳定性，不作为独立被试扩大自由度。
- **学习曲线：**预先定义 N₉₀、N₉₅ 和平台点；不以“与 Full model 不显著”单独证明等效。
- **个体差异保存：**由于 5 人只有 10 个非独立被试对，prediction consistency 主要作为描述性/探索性指标；显著性通过保持依赖结构的标签置换评估。
- **动态集成：**以完全独立测试集比较 Linear/Ridge 与刺激条件化模型；embedding 打乱测试作为关键负对照。只有测试性能提升且优于打乱对照时，才认为存在刺激条件化增益。

所有确认性假设、排除规则、随机种子、样本量网格、ROI 映射、超参数搜索范围和多重比较族将在查看测试结果前冻结。

## 10. 泛化分析

泛化只针对核心发现 F1：Linear Ensemble 的少样本优势。我们将按 re:vision generalization guide 的 Method 1 与 Method 2 使用官方划分；待获得正式数据包后，在预注册中填入准确的 split 名称与索引。若采用 Method 3，则使用官方 OOD 子集，并在分析前锁定具体类别。

泛化比较保持模型、ROI、校准样本量和指标不变，仅改变训练—测试刺激分布。主要问题是：在更严格的视觉分布偏移下，Linear/Ridge Ensemble 是否仍优于 Scratch，以及刺激条件化模型的增益是否保持。所有 OOD 结果与同分布复现分开报告。

## 实验流程总览

```mermaid
flowchart TD
    A["LAION-fMRI 图片、GLMsingle beta 与 ROI"] --> B["按图片身份划分训练、验证和共享测试集"]
    B --> C["4 名参考被试：完整个体编码模型"]
    B --> D["1 名目标被试：不同规模校准集"]
    C --> E["参考模型对目标图片生成 ROI 级预测"]
    D --> F["Scratch / Finetuned"]
    E --> G["Average / Linear / Ridge Ensemble"]
    E --> H["刺激条件化轻量集成"]
    D --> I["目标被试 Full individual 参考模型"]
    F --> J["独立共享图片测试"]
    G --> J
    H --> J
    I --> J
    J --> K["准确率、噪声上限、学习曲线、N90/N95"]
    J --> L["个体差异与刺激依赖机制分析"]
```

## 预期贡献与判定标准

本项目首先给出原线性集成方法在 LAION-fMRI 上的严格复现结果；其次检验视觉基础模型是否减少个体化所需的 fMRI 校准数据；最后以受控、轻量的刺激条件化集成检验固定跨被试权重的限制。无论结果是否优于原方法，都将报告失败结果、完整学习曲线和单被试异质性。

核心发现 F1 被视为得到支持，需要 Linear Ensemble 在多数单被试×ROI 分析中显著优于 Scratch，并在预注册的实质差异界限内接近 Full individual，而不是仅满足 p > 0.05。扩展模型只有在独立测试集、参数量/正则化控制和 embedding 打乱负对照下仍显示增益，才被视为有效。

## 风险与备选方案

| 风险 | 应对方案 |
|---|---|
| 只有 5 名被试 | 单被试置换、完整个案报告，不作宽泛人群推断 |
| 仅 4 个参考模型 | Ridge/收缩估计；报告参考人数敏感性分析 |
| 动态模型过拟合 | 冻结 embedding、小型权重生成器、嵌套验证、负对照；Transformer 仅作后续探索 |
| 特征维度与训练制度不公平 | 统一冻结、标准化、降维和 Ridge；可训练 ResNet 单列为严格复现条件 |
| ROI 对应或信噪比不足 | 预注册 ROI 映射；报告体素数、可靠性与筛选敏感性分析 |
| 训练/测试泄漏 | 以图片 ID 而非 trial 划分；共享图片完全保留到测试 |
| “不显著”被误作等效 | 使用预定义实质差异界限、相对性能和置信区间 |

## 参考资料

1. Gu, Z., Jamison, K., Sabuncu, M., & Kuceyeski, A. (2022). *Personalized visual encoding model construction with small data*. Communications Biology, 5. [https://doi.org/10.1038/s42003-022-04347-z](https://doi.org/10.1038/s42003-022-04347-z)
2. re:vision Suggested Studies. [https://re-vision-initiative.org/studies](https://re-vision-initiative.org/studies)
3. re:vision Replication & Generalization guidance. [https://re-vision-initiative.org/replication](https://re-vision-initiative.org/replication)
4. LAION-fMRI project. [https://laion-fmri.hebartlab.com/](https://laion-fmri.hebartlab.com/)

---

### 提交前待办

- [ ] 补全 1–3 名复现者的姓名、单位、邮箱和经验信息。
- [ ] 获得正式数据访问后，确认 ROI 名称、响应字段、官方 split 名称及 OOD 子集。
- [ ] 按 re:vision 官方 generalization guide 补全 Method 1/2 的准确操作。
- [ ] 与原作者确认关键实现细节，尤其是 ResNet-50 微调与 Finetuned 初始化。
- [ ] 将确认性复现与探索性扩展分别预注册。
- [ ] 将正文压缩/调整到官方约 1,300 词限制后提交。
