# Replication of personalized visual encoding with small data

**English** · [简体中文](README.zh-CN.md)

This project tests whether a linear ensemble of source participants' visual encoding models can approach a densely trained individual encoder with 300 target image–response presentations, and whether it preserves inter-individual differences.

| Item | Details |
| --- | --- |
| Original study | Gu, Jamison, Sabuncu, and Kuceyeski (2022), *Communications Biology*, 5, 1382 |
| Sources | [Paper](https://doi.org/10.1038/s42003-022-04347-z) · [Original implementation](https://github.com/zijin-gu/linear-ensemble) |
| Replication authors | Jinnan Jin and Zonglei Zhen |
| Contact | [jinjinnan1@outlook.com](mailto:jinjinnan1@outlook.com) |
| Status | Main analyses completed. This release contains the code used in the report and its run snapshots. |
| Datasets | [Natural Scenes Dataset (NSD)](https://naturalscenesdataset.org/) and [LAION-fMRI](https://laion-fmri.hebartlab.com/data_access.html) |

## Scope and protocol

- **Direct NSD benchmark.** Eight participants, four ROIs (V1v, FFA1, EBA, PPA), and raw ROI-mean beta responses. Compare Individual, Scratch, Fine-tuned, Linear Ensemble, and Average Ensemble. Split by image identity and retain repeated training presentations as separate records.
- **LAION-fMRI framework test.** Five participants, the same four main ROI labels, 1,492 shared test images, and frozen train-pool-based session normalization on fixed Allrep NC ≥ 20 voxel support. The fixed support uses all-trial finiteness. The `pool_nc20` audit checks finiteness scope conditional on the existing Allrep noise ceiling.
- **Main training.** ResNet-50, AdamW (learning rate `1e-4`, weight decay `0.01`), batch 32, accumulation 1. NSD Scratch reuses runs with the same protocol and split. Linear Ensemble fits OLS over frozen source predictions. Average Ensemble requires no target fitting.
- **Extensions.** NSD→LAION is a 7T-to-7T transfer test. The face-preference extension uses NSD-trained encoders, LAION face-ROI fits, and frozen BigGAN-deep-256. The original 3T NeuroGen comparison and the official re:vision generalization split were outside this run.
- **Metrics.** Accuracy is held-out Pearson correlation. Main model comparison and equivalence inference use participants as the statistical units. Linear accuracy averages 100 OLS fits. For the main single-fit ISC figure, Scratch/Fine-tuned use the first matched subset (`20261124`) and Linear uses repeat 0. Analysis scripts preserve the different aggregation rules and test families.

The original paper reported 300-presentation Linear Ensemble accuracy close to the dense NSD baseline. The replication's four-ROI NSD means were 0.517 (Linear) and 0.514 (Individual). In LAION-fMRI they were 0.539 and 0.530, with a paired difference of +0.0088 (90% CI −0.0044 to +0.0221, TOST p = 0.0136 at ±0.03). Accuracy equivalence and preservation of individual differences are evaluated separately. The small number of participants limits inference, and differences in response construction and acquisition limit absolute comparisons across datasets.

## Set up

Run commands from this project directory. Install Python 3.11 or 3.12 and the analysis dependencies. Install a compatible PyTorch/torchvision pair for the CUDA version on your system before training. Install the optional BigGAN dependencies in a separate environment if needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/zijin-gu/linear-ensemble.git code/source_code
git -C code/source_code checkout 6031f754
export PYTHONPATH="$PWD/code/mycode:$PWD/code/mycode/experiments"
```

CUDA is required for encoder training and image synthesis. The LAION and face launchers were written for a two-GPU Linux run under `~/projects/revision`, with a Python interpreter at `~/pytorch/bin/python`. Some data-preparation commands also use institutional storage defaults. Set up the expected paths or adapt the launcher settings to your environment. Training time depends on hardware, validation stopping, and which parts of the grid are rerun.

## Run order

| Report component | Scripts and required inputs |
| --- | --- |
| NSD preparation | [Data preparation](code/mycode/data_prep/prepare_nsd_author_format.py), [feature extraction](code/mycode/data_prep/extract_nsd_resnet_features.py), and [split audit](code/mycode/experiments/audit_nsd_protocol.py). Obtain NSD images, single-trial betas, and ROI definitions through the official dataset. |
| LAION preparation | [Freeze and audit the LAION run](code/mycode/data_prep/run_laion_voxelz_v1.sh). Use the `main` and `face` scopes separately with the corresponding eligible-unit tables and frozen manifests. The main trainer expects `data/laion_voxelz_v1/main`. |
| NSD training and ensembling | [Individual source trainer](code/mycode/experiments/train_nsd_individual_source.py), [small-data models](code/mycode/experiments/train_nsd_small_data_paper.py), [Linear/Average](code/mycode/experiments/run_nsd_ensemble_raw.py). Always pass `--optimizer adamw --accum 1` and a fresh `--output-dir` to Individual training. Point downstream jobs to the resulting checkpoints. |
| LAION training and ensembling | [Final AdamW launcher](code/mycode/experiments/run_laion_v1_adamw_accum1.sh). Pass a new output directory under `results/laion_voxelz_v1`. The launcher snapshots the trainer and saves the run manifest. |
| Accuracy, ISC and report figures | [LAION statistics](code/mycode/experiments/compute_laion_adamw_accum1_stats.py), [single-fit ISC](code/mycode/experiments/compute_single_fit_isc.py), [final inference](code/mycode/experiments/finalize_replication_statistics.py), and [Figures 1–4 map](ARTIFACTS.md#figures-and-statistics). |
| NSD→LAION transfer | [Transfer fitting](code/mycode/experiments/nsd_to_laion_ensemble_v1.py), [300-presentation ISC](code/mycode/experiments/analyze_transfer_300_isc.py), and [natural/OOD analysis](code/mycode/experiments/analyze_laion_natural_vs_ood.py). Use the retrained NSD checkpoints and frozen LAION targets. |
| Figure 5 | [Face training, transfer, and generation](code/mycode/experiments/run_face_adamw_accum1.sh), [reviewed-label analysis](code/mycode/experiments/analyze_fig5_reviewed_labels.py), and [assembly](code/mycode/experiments/plot_fig5_reviewed.py). Exact reanalysis requires the reviewed label file and generated images from the reported run. |

For example, train the NSD source encoders with paths appropriate for your installation:

```bash
python code/mycode/experiments/train_nsd_individual_source.py \
  --subjects 1 2 3 4 5 6 7 8 --rois V1v FFA1 EBA PPA \
  --optimizer adamw --accum 1 --gpu 0 \
  --source-dir "$PWD/code/source_code" \
  --prepared-dir "$PWD/data/nsd_preprocessed/nsddata" \
  --features-dir "$PWD/data/nsd_preprocessed/features" \
  --output-dir "$PWD/results/nsd_individual20k_adamw_accum1_20261123"
```

See [artifact layout and run provenance](ARTIFACTS.md) for the input directories expected by the analysis and plotting scripts. Original datasets, processed fMRI data, checkpoints, generated image grids and reviewer annotation files are external inputs. A fresh checkout provides the code and documentation. Exact numerical reruns require the corresponding frozen artifacts.

AI tools assisted with report formatting, figure generation, and writing parts of the code.
