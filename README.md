# Personalized visual encoding with small data

**English** · [简体中文](README.zh-CN.md)

This re:vision study replicates the small-data visual encoding framework of Gu, Jamison, Sabuncu, and Kuceyeski (2022). We test whether a linear ensemble of other participants' visual encoding models can approach the accuracy of a densely trained individual model using 300 target image–response presentations, and whether the ensemble preserves inter-individual differences.

**Replication authors** Jinnan Jin and Zonglei Zhen

**Original study** [Paper](https://doi.org/10.1038/s42003-022-04347-z) · [Original code](https://github.com/zijin-gu/linear-ensemble)

## What we studied

| Analysis | Scope |
| --- | --- |
| NSD direct replication | Eight participants and four visual ROIs (V1v, FFA1, EBA, PPA). Compare Individual, Scratch, Fine-tuned, Linear Ensemble, and Average Ensemble. |
| LAION-fMRI framework replication | An independent five-participant 7T dataset. Evaluate the same five model families with frozen session-normalized responses. |
| NSD-to-LAION extensions | Test 7T-to-7T transfer with NSD source encoders and evaluate BigGAN-generated face preferences in three LAION-fMRI face ROIs. |

At 300 presentations, the four-ROI mean prediction correlations for the Linear Ensemble and dense Individual model were **0.517 and 0.514 in NSD**, and **0.539 and 0.530 in LAION-fMRI**. Prediction accuracy and preservation of inter-individual differences are evaluated separately. NSD-to-LAION transfer and the face-preference analysis are extensions of the original design.

## Code and reproduction

The main training protocol uses **AdamW**, batch size **32**, gradient accumulation **1**, and learning rate **1e-4**.

| Where to start | What it covers |
| --- | --- |
| [Project README](papers/personalized-visual-encoding/README.md) | Environment, data preparation, training protocol, and run order. |
| [Preprocessing](papers/personalized-visual-encoding/code/mycode/data_prep) | NSD splits and ROI responses, LAION frozen voxel support, session normalization, and audits. |
| [Training and analysis](papers/personalized-visual-encoding/code/mycode/experiments) | Individual and small-data models, ensemble fitting, accuracy and ISC analyses, transfer, and figure generation. |
| [BigGAN workflow](papers/personalized-visual-encoding/code/mycode/biggan) | Class ranking and activation-guided image synthesis. |
| [Figures, inputs, and run provenance](papers/personalized-visual-encoding/ARTIFACTS.md) | Figure-to-script map, required artifacts, and locations of exact training snapshots. |

The repository contains source code and run snapshots. Exact numerical reproduction requires the frozen data splits, response arrays, checkpoints, and prediction exports described in the artifact guide. Obtain the original datasets from [NSD](https://naturalscenesdataset.org/) and [LAION-fMRI](https://laion-fmri.hebartlab.com/data_access.html).
