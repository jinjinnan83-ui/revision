#!/usr/bin/env bash
# v1 analysis pipeline (analysis only; no training).
#   bash run_v1_analysis.sh [scope] [variant]
#
# Expects results/laion_voxelz_v1/<scope>/{individual20k,scratch_model,
# finetuned_model,ensemble} and data/laion_voxelz_v1/<scope> to exist.
set -euo pipefail
SCOPE="${1:-main}"
VARIANT="${2:-all_nc20}"
if [ "$SCOPE" != "main" ]; then
  echo "run_v1_analysis.sh currently supports only scope=main; use run_v1_face_pipeline.sh for face" >&2
  exit 2
fi
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
DATA_ROOT="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE"
RES_ROOT="$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE"
RESP="$DATA_ROOT/$VARIANT/main/roi_responses"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
"$PY" code/mycode/data_prep/prepare_laion_voxelz_v1.py \
  --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" --out-root "$DATA_ROOT" \
  >/dev/null
mkdir -p "$RES_ROOT/paper_significance" "$RES_ROOT/isc" "$RES_ROOT/figures"

echo "[v1-analysis] noise ceiling"
"$PY" code/mycode/experiments/compute_laion_noise_ceiling_v1.py \
  --scope "$SCOPE" --variant "$VARIANT" --response-dir "$RESP" \
  --analysis-units "$DATA_ROOT/analysis_units" \
  --out-dir "$RES_ROOT/paper_significance" --seed 20261119
"$PY" -c "import sys; sys.path.insert(0,'code/mycode/experiments'); import v1_analysis; v1_analysis.PROJECT=__import__('pathlib').Path('$PWD'); v1_analysis.write_analysis_manifest(__import__('pathlib').Path('$RES_ROOT/paper_significance'), __import__('pathlib').Path('code/mycode/experiments/compute_laion_noise_ceiling_v1.py'), scope='$SCOPE', variant='$VARIANT', seed=20261119)"

echo "[v1-analysis] ISC repeat prediction + analysis"
bash code/mycode/experiments/run_v1_isc_repeat_analysis.sh \
  "$SCOPE" "$VARIANT" "${GPU:-0}"

echo "[v1-analysis] paper significance"
"$PY" code/mycode/experiments/analyze_laion_paper_significance_v1.py \
  --scope "$SCOPE" --root "$RES_ROOT" --out-dir "$RES_ROOT/paper_significance" \
  --analysis-units "$DATA_ROOT/analysis_units" \
  --ensemble-status "$RES_ROOT/ensemble/ensemble_status.csv" \
  --expected-repeats 100 --n-boot 10000 --seed 20261119
"$PY" code/mycode/experiments/make_model_comparison_v1.py \
  --accuracy "$RES_ROOT/paper_significance/accuracy_subject_values.csv" \
  --out-dir "$RES_ROOT/model_comparison"

"$PY" -c "import sys; sys.path.insert(0,'code/mycode/experiments'); import v1_analysis; v1_analysis.PROJECT=__import__('pathlib').Path('$PWD'); v1_analysis.write_analysis_manifest(__import__('pathlib').Path('$RES_ROOT/isc'), [__import__('pathlib').Path('code/mycode/experiments/analyze_laion_isc_v1.py'), __import__('pathlib').Path('code/mycode/experiments/summarize_laion_isc_repeats_v1.py')], scope='$SCOPE', variant='$VARIANT', seed=20261119, inputs={'repeat_root': __import__('pathlib').Path('$RES_ROOT/isc_training_repeats')})"

echo "[v1-analysis] figures"
"$PY" code/mycode/experiments/make_laion_paper_figures_v1.py \
  --scope "$SCOPE" --analysis-dir "$RES_ROOT/paper_significance" \
  --isc-dir "$RES_ROOT/isc" --out-dir "$RES_ROOT/figures"
"$PY" code/mycode/experiments/make_nsd_to_laion_figure_v1.py \
  --scope "$SCOPE" --out-dir "$RES_ROOT/figures"
"$PY" -c "import sys; sys.path.insert(0,'code/mycode/experiments'); import v1_analysis; v1_analysis.PROJECT=__import__('pathlib').Path('$PWD'); v1_analysis.write_analysis_manifest(__import__('pathlib').Path('$RES_ROOT/figures'), [__import__('pathlib').Path('code/mycode/experiments/make_laion_paper_figures_v1.py'), __import__('pathlib').Path('code/mycode/experiments/make_nsd_to_laion_figure_v1.py')], scope='$SCOPE', variant='$VARIANT', seed=20261119)"

echo "[v1-analysis] report"
"$PY" code/mycode/experiments/make_laion_paper_significance_report_v1.py \
  --analysis-dir "$RES_ROOT/paper_significance" \
  --isc-summary "$RES_ROOT/isc/isc_summary.csv" \
  --output "$RES_ROOT/paper_significance/LAION_paper_significance.md"
echo "analysis pipeline complete"
