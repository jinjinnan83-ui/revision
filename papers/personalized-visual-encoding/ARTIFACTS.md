# Inputs and run provenance

**English** · [简体中文](ARTIFACTS.zh-CN.md)

Paths below are relative to the paper project. Keep each run in a distinct directory and use the manifest and checkpoint hashes to verify provenance before combining files.

| Location | Contents expected by the report scripts |
| --- | --- |
| `code/source_code/` | The upstream linear-ensemble implementation at commit `6031f754`. Install separately as described in the README. |
| `data/nsd_preprocessed/` | Prepared NSD ROI responses and image splits, plus per-subject stimulus arrays in `features/`. |
| `data/laion_voxelz_v1/main/` and `data/laion_voxelz_v1/face/` | Server training layout. Each scope has a run manifest, analysis units, and frozen response arrays. Main analysis uses `all_nc20/main/roi_responses`. |
| `data/laion_voxelz_v1_main/` | Local analysis mirror of the frozen main responses, analysis units, and noise ceilings. This is the layout expected by the final report statistics. |
| `results/nsd_individual20k_adamw_accum1_20261123/` | Final NSD checkpoints, prediction exports, ensembles, and matched-300 robustness inputs. Transfer artifacts are under `nsd_to_laion_transfer/`. |
| `results/laion_voxelz_v1/main_adamw_accum1_20261123/` | Server path used by LAION training and recovery. The final report scripts read the synced run as `results/laion_voxelz_v1_adamw_accum1_20261123/`. |
| `output/adamw_accum1_results/` | Model-by-subject accuracy tables and the `final_training_figures/source/` input tree used by figure assembly. Seed-specific Scratch/Fine-tuned predictions must remain aligned to the test image IDs. |
| `results/face_adamw_accum1_20261123/` and `results/laion_face_adamw_accum1_20261123/` | Local Figure 5 layout. The former holds generated images and reviewed labels. The latter holds the face preference summary measured from the held-out fMRI responses. |

`provenance/` contains snapshots of the exact NSD and LAION training code or launch commands synced from the named runs. Use them to trace the optimizer, batch and gradient accumulation settings. They retain their paths and assumptions from the original server execution. The LAION launcher stages its train scripts in the run directory. The NSD training snapshot supports both Adam and AdamW, so the final-run flags must be supplied explicitly. Shared legacy-named files under `code/mycode/` are present where required by the frozen manifest or its dependency chain.

## Figures and statistics

| Figure or analysis | Entry point | Relevant input or output |
| --- | --- | --- |
| Figure 1 | [Model overview](code/mycode/experiments/plot_encoding_methods_overview.py) | Conceptual overview of the five model families. |
| Figures 2–3 | [Main assembly](code/mycode/experiments/assemble_adamw_report_figures.py) | Separate learning curves and seven-condition contrasts. Uses the NSD and LAION subject-level tables, NSD Scratch/Fine-tuned training CSVs, noise ceilings, and LAION post-hoc and Fisher-*z* paired-test tables. |
| Figure 4 | [ISC figure](code/mycode/experiments/plot_isc_five_models.py) · [single-fit ISC](code/mycode/experiments/compute_single_fit_isc.py) | Test-order-aligned target and prediction arrays. Main results use the matched single fits. |
| Figure 5 | [Verified label analysis](code/mycode/experiments/analyze_fig5_reviewed_labels.py) · [Figure 5 assembly](code/mycode/experiments/plot_fig5_reviewed.py) | Requires generated images, verified labels and the Figure 5a workflow asset. The [structured permutation check](code/mycode/experiments/check_fig5_within_subject_permutation.py) independently reproduces the final exact within-participant ROI permutation from the Figure 5e table. It does not rerun the archived bootstrap. |
| LAION focal accuracy and equivalence | [LAION stats](code/mycode/experiments/compute_laion_adamw_accum1_stats.py) · [Final inference](code/mycode/experiments/finalize_replication_statistics.py) | Per-model and per-ROI result CSVs, frozen targets, individual predictions, and OLS parameter arrays. Bootstrap and permutation require the aligned prediction vectors. |
| Subset robustness | [Five matched subsets and ISC](code/mycode/experiments/compute_isc_subset_robustness.py) | Seeds 20261124–20261128. Each comparison uses a shared 300-presentation training subset for Scratch and Fine-tuned. |

The figure outputs are separate from the training checkpoints. A successful syntax or unit test verifies code structure, while a numerical reproduction requires the frozen datasets, split manifests, weights, and prediction exports listed above.
