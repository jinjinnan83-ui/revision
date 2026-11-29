# AI × Neuroscience Paper Reproduction Hub

一个面向 **AI、视觉神经科学、fMRI、脑编码/解码与脑机接口** 的多人协作论文复现项目。

本仓库采用“**个人分支开发 + Pull Request 审核 + 主分支共享**”的协作方式。每位成员负责至少一篇论文或一个技术模块，在自己的分支中完成复现、代码、技术说明与知识笔记，再通过 Pull Request 合并到 `main`。

> 当前重点方向：使用 LAION-fMRI 复现少样本个体化视觉编码模型，并探索建立 personalized visual encoding model 所需的校准数据量。

**已公开的复现代码**：[少数据个体化视觉编码（Gu et al., 2022）](papers/personalized-visual-encoding/README.md)

---

## 1. 项目目标

- 复现 AI × Neuroscience 领域的代表性论文；
- 积累可运行、可验证、可复用的研究代码；
- 整理 fMRI、CNN、视觉编码/解码、迁移学习和集成学习等知识；
- 记录复现失败、环境问题和解决方案；
- 在严格复现的基础上发展新的研究问题；
- 通过代码审核提高研究的透明度与可重复性。

---

## 2. 核心协作原则

1. **禁止直接向 `main` 提交代码。** 所有修改必须先进入个人分支，再通过 Pull Request 合并。
2. **一项任务对应一个分支。** 不要把多篇论文或多个无关任务混在同一个分支中。
3. **一篇论文对应一个独立目录。** 论文代码、笔记、配置和结果应放在同一项目目录下。
4. **共享内容进入公共目录。** 能被两篇及以上复现使用的代码或知识，分别放入 `shared/` 或 `knowledge/`。
5. **原始数据和大型模型不上传 GitHub。** 仓库只保存下载说明、数据结构说明和必要的小型示例。
6. **结果必须可追溯。** 重要结果需要记录数据版本、代码版本、参数、随机种子和运行环境。
7. **复现结果可以失败。** 不得只保留成功结果；无法复现、结果偏差和负结果同样需要如实记录。

### 为什么成果需要合并到 `main`

个人分支是临时开发空间，不是长期成果目录。如果内容永远只存在个人分支中，其他成员难以发现、引用或继续维护。因此：

```text
个人分支完成工作
        ↓
提交 Pull Request
        ↓
成员审核与修改
        ↓
合并到 main，成为共享成果
```

分支合并后可以继续保留，也可以删除后在下一项任务中创建新分支。

---

## 3. 仓库目录结构

```text
.
├── README.md                     # 项目首页与协作指南
├── papers/                       # 各篇论文的独立复现项目
│   ├── personalized-encoding/
│   │   ├── README.md             # 论文信息、复现范围与运行方法
│   │   ├── configs/              # 实验配置，不包含密钥或本机路径
│   │   ├── src/                  # 正式源代码
│   │   ├── notebooks/            # 探索与演示 Notebook
│   │   ├── tests/                # 关键处理与模型测试
│   │   ├── scripts/              # 训练、评估和批处理入口
│   │   ├── notes/                # 论文精读与技术笔记
│   │   ├── results/              # 小型结果表、图和结果说明
│   │   └── environment/          # requirements.txt 或 environment.yml
│   └── mindeye/
│       └── ...
├── shared/                       # 跨项目复用代码
│   ├── data/                     # 通用数据加载与划分工具
│   ├── fmri/                     # ROI、beta、噪声上限等处理工具
│   ├── models/                   # 通用模型组件
│   ├── metrics/                  # 相关、检索、个体差异等指标
│   └── visualization/            # 通用绘图函数
├── knowledge/                    # 共享知识库
│   ├── fmri/
│   ├── neuroscience/
│   ├── deep-learning/
│   ├── statistics/
│   └── reproducibility/
├── docs/                         # 项目级研究方案、会议纪要和决策记录
├── templates/                    # 可复制的论文项目或实验记录模板
└── data/README.md                # 数据获取与本地目录说明；不放原始数据
```

### 目录使用规则

- `papers/<paper-slug>/`：只放该论文专属内容；`paper-slug` 使用简短英文小写和连字符。
- `shared/`：只有已经被多个项目使用，或明确设计为跨项目复用的代码才能进入。
- `knowledge/`：记录可独立阅读的知识，不复制论文 README 中已有内容。
- `results/`：可上传小型图表、汇总 CSV 和 Markdown 结果；不要上传大型 checkpoint、完整日志或数据缓存。
- `notebooks/`：用于探索和展示；稳定、可复用的逻辑应移入 `src/` 或 `shared/`。
- `data/`：GitHub 中只保留说明文件。本地数据、fMRI 文件和刺激图片必须加入 `.gitignore`。

---

## 4. 分支规范

### 4.1 分支命名

统一格式：

```text
类型/成员名-任务简称
```

允许的类型：

| 类型 | 用途 | 示例 |
|---|---|---|
| `paper/` | 新论文复现 | `paper/isa-personalized-encoding` |
| `feature/` | 新功能或实验 | `feature/lin-ridge-ensemble` |
| `fix/` | 修复错误 | `fix/roi-mask-alignment` |
| `docs/` | 笔记或文档 | `docs/chen-fmri-basics` |
| `refactor/` | 不改变结果的代码整理 | `refactor/data-loader` |

命名要求：

- 使用英文小写字母、数字和连字符；
- 不使用空格、中文或下划线；
- 名称应能看出负责人和任务；
- 不使用长期通用分支，如 `test`、`new`、`my-branch`。

### 4.2 创建个人任务分支

每次创建分支前，先同步 `main`：

```bash
git switch main
git pull origin main
git switch -c paper/your-name-paper-slug
```

示例：

```bash
git switch -c paper/isa-personalized-encoding
```

### 4.3 保持分支同步

开发期间定期同步主分支，降低最终冲突：

```bash
git fetch origin
git merge origin/main
```

如果发生冲突，先在个人分支解决并重新运行相关检查，不要在 `main` 上直接解决。

### 4.4 分支边界

一个分支只解决一个明确问题。例如：

- 论文初始复现使用 `paper/isa-personalized-encoding`；
- 后续新增 Ridge ensemble 使用 `feature/isa-ridge-ensemble`；
- 修复数据泄漏使用 `fix/isa-train-test-leakage`。

这样可以让每个 Pull Request 保持小而清楚，也方便撤销或复查。

---

## 5. 每篇论文必须提交的内容

每个 `papers/<paper-slug>/README.md` 至少应包含：

1. **论文信息**：题目、作者、年份、论文链接和官方代码链接；
2. **研究问题**：论文试图回答什么；
3. **核心方法**：数据、被试、脑区、模型、训练和统计方法；
4. **复现范围**：哪些实验严格复现，哪些不做，哪些属于扩展；
5. **数据匹配**：原论文数据与当前数据的相同点和不同点；
6. **运行说明**：环境、数据目录、命令、预计硬件和运行时间；
7. **评价指标**：指标定义、统计单位和成功标准；
8. **复现结果**：原论文结果与本项目结果并列比较；
9. **技术说明**：复现中使用的 AI、fMRI 或统计技术；
10. **限制与问题**：失败结果、偏差来源、尚未解决的问题；
11. **复现状态**：计划中、进行中、部分完成、已完成或暂停；
12. **负责人和贡献者**。

建议在论文 README 顶部加入状态信息：

```markdown
| 项目 | 内容 |
|---|---|
| 负责人 | @github-username |
| 状态 | 进行中 |
| 数据集 | LAION-fMRI |
| 最后更新 | YYYY-MM-DD |
| 对应分支 | paper/name-paper-slug |
```

---

## 6. 共享代码与知识笔记规范

### 6.1 共享代码

提交到 `shared/` 的代码必须：

- 有清楚的函数或模块说明；
- 不包含个人电脑的绝对路径；
- 不包含账号、Token、密码和密钥；
- 给出输入、输出和最小使用示例；
- 对关键逻辑提供测试；
- 标明适用的数据版本和假设；
- 尽量避免复制粘贴已有模块。

如果代码目前只服务于一篇论文，先放在该论文的 `src/` 中。确认其他项目也需要后，再单独提交 PR 移入 `shared/`。

### 6.2 知识笔记

知识笔记文件采用英文小写命名，例如：

```text
knowledge/fmri/glmsingle-beta.md
knowledge/deep-learning/ensemble-learning.md
knowledge/statistics/equivalence-testing.md
```

每篇笔记建议包含：

- 一句话定义；
- 直观解释；
- 必要公式或流程；
- 在本项目中的用途；
- 常见误区；
- 参考资料及访问日期。

不得把未经核实的 AI 输出直接作为事实提交。涉及论文结论、数据集参数和软件行为时，应链接原论文、官方文档或源码。

---

## 7. Git 提交规范

提交信息统一使用：

```text
类型(范围): 简短说明
```

常用类型：

| 类型 | 含义 |
|---|---|
| `feat` | 新功能或新实验 |
| `fix` | 修复错误 |
| `docs` | 文档或笔记 |
| `test` | 测试 |
| `refactor` | 代码重构 |
| `result` | 新实验结果 |
| `chore` | 环境、配置或维护工作 |

示例：

```text
feat(encoding): add leave-one-subject ensemble
fix(data): prevent shared images from entering calibration set
docs(fmri): explain ROI-level beta averaging
result(ffa1): add 300-sample learning curve
```

提交要求：

- 每次提交只表达一个主要变化；
- 不提交无法运行的半成品到准备审核的 PR；
- 不使用 `update`、`changes`、`final version` 等含义不清的信息；
- 生成结果时，在说明中记录配置和随机种子；
- 提交前检查是否误传数据、密钥、大文件或本机路径。

常用操作：

```bash
git status
git add <需要提交的文件>
git commit -m "feat(encoding): add linear ensemble baseline"
git push -u origin paper/your-name-paper-slug
```

不建议不加检查地使用 `git add .`，避免把数据、缓存或临时文件一起上传。

---

## 8. Pull Request 规范

### 8.1 什么时候提交 PR

满足以下条件后再申请合并：

- 当前任务范围已经完成；
- 代码能够按 README 中的方法运行；
- 已删除调试代码、本机路径和无关文件；
- 新增结果已注明数据、配置、随机种子和评价方法；
- 与 `main` 同步后没有未解决冲突；
- 自己已经完整阅读一次变更内容。

较大的论文复现可以先开 **Draft Pull Request**，用于展示进度和讨论；达到可审核状态后再转换为正式 PR。

### 8.2 PR 标题

格式：

```text
[类型] 简短、具体的任务描述
```

示例：

```text
[Paper] Add personalized visual encoding reproduction
[Feature] Add Ridge ensemble baseline
[Fix] Remove shared-image leakage from calibration split
[Docs] Add GLMsingle beta knowledge note
```

### 8.3 PR 描述模板

创建 Pull Request 时复制并填写以下内容：

```markdown
## 本次修改

简要说明完成了什么，以及为什么需要这项修改。

## 修改类型

- [ ] 新论文复现
- [ ] 新实验或功能
- [ ] 错误修复
- [ ] 共享代码
- [ ] 知识笔记或文档
- [ ] 实验结果

## 主要文件

- `path/to/file`：用途
- `path/to/file`：用途

## 数据与实验设置

- 数据集及版本：
- 被试与 ROI：
- 训练/验证/测试划分：
- 随机种子：
- 关键配置：

## 验证方式

说明运行了哪些测试、命令或人工检查，并给出核心结果。

## 与原论文的关系

- [ ] 严格复现
- [ ] 概念性复现
- [ ] 扩展或创新分析
- [ ] 不适用

说明与原论文相同和不同的部分。

## 自检清单

- [ ] 没有直接修改 `main`
- [ ] 没有上传原始数据、受限文件或大型模型
- [ ] 没有密钥、Token、密码或个人绝对路径
- [ ] README 已更新，运行方法清楚
- [ ] 训练集、验证集和测试集不存在已知泄漏
- [ ] 关键结果可追溯到配置和代码版本
- [ ] 新增共享代码具有说明或测试
- [ ] 引用和链接已核对

## 已知限制与待办事项

列出尚未解决的问题；没有则写“无”。

## 希望 Reviewer 重点检查

指出最需要审核的逻辑、统计方法、数据划分或结果解释。
```

### 8.4 PR 大小

- 一个 PR 只解决一个主题；
- 论文初始导入可以较大，但代码、共享模块和知识笔记应尽量分开；
- 不要在修复错误的 PR 中顺便重构整个项目；
- 如果变更难以审核，应主动拆成多个有顺序的 PR。

### 8.5 审核规则

每个正式 PR 至少需要 **1 名非作者成员批准**。涉及以下高风险内容时，建议由熟悉相应领域的成员重点审核：

- 数据划分、共享图片使用和潜在信息泄漏；
- fMRI 预处理、ROI 掩膜和 beta 对齐；
- 统计单位、置换检验和多重比较；
- 模型评价指标和与原论文的可比性；
- 大规模训练成本或不可逆的数据处理。

Reviewer 应检查：

1. 研究问题与实现是否一致；
2. 数据是否正确配对，训练和测试是否隔离；
3. 代码能否按照说明运行；
4. 指标与统计方法是否合理；
5. 结果是否被过度解释；
6. 是否沉淀了真正可复用的内容。

作者应逐条回应审核意见。讨论达成一致后，由维护者使用 **Squash and merge** 合并，使 `main` 的历史保持清晰。

---

## 9. 从认领论文到合并成果的完整流程

### Step 1：认领任务

先在 Issue 或项目讨论区说明：

- 论文名称和链接；
- 负责人；
- 计划复现的实验；
- 预计使用的数据和技术；
- 是否会修改共享代码。

确认没有重复认领后再开始。如果多人复现同一论文，应明确分工或保留不同研究目标。

### Step 2：创建分支和论文目录

```bash
git switch main
git pull origin main
git switch -c paper/your-name-paper-slug
```

在 `papers/<paper-slug>/` 中建立 README、代码、环境和结果目录。

### Step 3：先写复现计划

在大规模运行前，先提交：

- 原论文核心结论；
- 数据匹配与差异；
- 复现范围；
- 数据划分；
- 指标和统计方法；
- 预计资源和风险。

建议尽早打开 Draft PR，让其他成员提前检查设计，尤其是数据泄漏和统计问题。

### Step 4：实现与记录

- 小步提交代码；
- 固定随机种子；
- 保存配置和小型结果；
- 把稳定逻辑从 Notebook 移入正式模块；
- 记录失败实验和设计变更原因。

### Step 5：自检

在 PR 前确认：

```text
代码可运行
数据未泄漏
结果可追溯
文档已更新
没有敏感信息或大型文件
```

### Step 6：Pull Request 与审核

推送分支，在 GitHub 创建 PR：

```bash
git push -u origin paper/your-name-paper-slug
```

填写完整 PR 模板，邀请至少一名成员审核，并根据意见修改。

### Step 7：合并与后续维护

审核通过后合并到 `main`。新实验、新修复或新知识模块应从最新 `main` 创建新的任务分支，不要长期在已经合并的旧分支上继续堆积修改。

---

## 10. 研究可重复性最低要求

每个正式实验至少记录：

| 类别 | 必须记录的内容 |
|---|---|
| 数据 | 数据集、版本、被试、ROI、纳入与排除规则 |
| 划分 | 训练/验证/测试规则，是否涉及共享图片或重复呈现 |
| 模型 | 模型名称、初始化、损失函数和关键超参数 |
| 运行 | 软件版本、硬件、随机种子和运行入口 |
| 评价 | 指标定义、统计单位、置信区间或检验方法 |
| 结果 | 汇总指标、个体结果、失败情况和已知限制 |
| 追踪 | 对应 commit、配置文件和结果文件路径 |

对于 fMRI 研究，图片或 trial 数量不能代替被试数量。组水平结论必须以被试为统计单位，并清楚区分：

- 被试内结果；
- 密集采样个案的描述性结论；
- 可推广至更大人群的推断。

---

## 11. 数据、版权与安全

禁止上传：

- 原始或派生 fMRI 大型数据；
- 数据使用协议禁止再分发的刺激图片或元数据；
- 未经许可的论文 PDF；
- API Key、访问 Token、密码和私钥；
- 包含个人身份信息的文件；
- 大型模型 checkpoint、缓存和训练日志。

推荐上传：

- 官方数据下载链接；
- 数据申请步骤；
- 文件结构和字段说明；
- 不含真实敏感数据的小型模拟示例；
- 可重新生成结果的脚本和配置。

引用论文、数据集或第三方代码时，应保留作者、来源、许可证和链接。第三方代码不得在不符合许可证的情况下复制进本仓库。

---

## 12. 推荐的 GitHub 仓库设置

仓库管理员建议在 GitHub 中为 `main` 开启 Branch protection：

- Require a pull request before merging；
- Require at least 1 approval；
- Dismiss stale approvals when new commits are pushed；
- Require conversation resolution before merging；
- Block force pushes；
- Block deletions；
- 如已配置自动测试，启用 Require status checks to pass。

同时建议添加：

- `.gitignore`：忽略数据、模型、日志、缓存和本地环境；
- `LICENSE`：说明代码和文档的使用范围；
- `CITATION.cff`：方便他人引用仓库；
- Issue labels：`paper`、`experiment`、`bug`、`data`、`documentation`、`help wanted`；
- CODEOWNERS：为共享数据处理、统计或模型目录指定审核者。

---

## 13. 当前项目登记表

| 论文或模块 | 负责人 | 分支 | 数据集 | 状态 | PR |
|---|---|---|---|---|---|
| Personalized visual encoding model | 待认领 | `paper/name-personalized-encoding` | LAION-fMRI | 计划中 | — |
| MindEye retrieval | 待认领 | `paper/name-mindeye` | LAION-fMRI | 计划中 | — |
| GNet visual hierarchy | 待认领 | `paper/name-gnet-hierarchy` | LAION-fMRI | 计划中 | — |
| fMRI preprocessing notes | 待认领 | `docs/name-fmri-preprocessing` | — | 计划中 | — |

成员开始工作后，请通过 PR 更新此表，不要直接修改 `main`。

---

## 14. 当前重点研究问题

个体化视觉编码复现项目拟回答：

1. 使用少量目标被试数据时，线性集成是否优于从头训练和微调？
2. 只有 4 名参考被试时，原论文的少样本优势能否复现？
3. V1v、FFA1、EBA 和 PPA 达到完整模型 90% 或 95% 性能分别需要多少校准数据？
4. 模型在提高预测准确率的同时，是否保留了被试间差异？
5. 在扫描次数固定时，更多不同图片与更多重复呈现，哪一种更有效？
6. 使用视觉特征选择多样化校准图片，能否减少所需的 fMRI 数据？

以上问题应区分“严格复现”和“扩展分析”，并将结论限定在当前数据、被试、ROI 和模型范围内。

---

## 15. 快速开始

```bash
# 1. 克隆仓库
git clone <repository-url>
cd <repository-name>

# 2. 同步主分支
git switch main
git pull origin main

# 3. 创建自己的任务分支
git switch -c paper/your-name-paper-slug

# 4. 完成修改后提交
git status
git add <files>
git commit -m "feat(paper): initialize reproduction project"
git push -u origin paper/your-name-paper-slug

# 5. 在 GitHub 中创建 Pull Request，目标分支选择 main
```

第一次参与时，如对目录、数据或任务边界不确定，请先创建 Issue 或 Draft PR 讨论，不要在本地积累大量无法合并的修改。

---

## 16. 贡献者约定

参与本项目即表示同意：

- 尊重不同学科背景，解释必要术语；
- 对代码、结果和引用保持诚实；
- 将批评指向方法和证据，不针对个人；
- 及时说明不确定性、失败和潜在错误；
- 不夸大由少量被试或单一数据集得到的结论；
- 在使用他人代码、笔记或实验成果时明确署名。

欢迎对论文复现、技术模块、知识笔记、测试和文档作出贡献。

---

## License

本仓库许可证尚待维护者确定。在正式添加 `LICENSE` 前，请勿默认仓库内容可以被任意复制、修改或用于商业用途。论文、数据集和第三方代码分别受其原始许可证与使用协议约束。

