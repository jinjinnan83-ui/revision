#!/usr/bin/env bash
# v1 ensemble pipeline: individual predictions -> average/linear ensembles
# -> NSD-source transfer ensembles.
#   bash run_v1_ensemble_pipeline.sh [scope] [variant]
set -euo pipefail
SCOPE="${1:-main}"
VARIANT="${2:-all_nc20}"
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
PREPARE="code/mycode/data_prep/prepare_laion_voxelz_v1.py"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
DATA="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/$VARIANT/main/roi_responses"
UNITS="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/analysis_units"
RUN_MANIFEST="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/run_manifest.json"
BASE="$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE"
CKPT="$BASE/individual20k"
PRED="$CKPT/preds"
ENS="$BASE/ensemble"
NSD_PRED="$BASE/nsd_to_laion_source_predictions"
NSD_OUT="$BASE/nsd_to_laion_ensemble"
mkdir -p "$PRED" "$ENS" "$NSD_PRED"
"$PY" "$PREPARE" --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  >/dev/null

"$PY" code/mycode/experiments/gen_individual_predictions.py \
  --ckpt_dir "$CKPT" --out_dir "$PRED" --gpu 0 \
  --analysis-units "$UNITS" --run-manifest "$RUN_MANIFEST" \
  --wait --wait-timeout "${WAIT_TIMEOUT:-86400}"

"$PY" code/mycode/experiments/exp_ensemble.py \
  --pred_dir "$PRED" --out_dir "$ENS" \
  --response_dir "$DATA" --analysis-units "$UNITS" \
  --run-manifest "$RUN_MANIFEST" --n_repeats 100

"$PY" code/mycode/experiments/nsd_to_laion_ensemble_v1.py \
  --gpu 0 --prediction-only --prediction-dir "$NSD_PRED"

"$PY" code/mycode/experiments/nsd_to_laion_ensemble_v1.py \
  --gpu 0 --fit-only --response-dir "$DATA" \
  --analysis-units "$UNITS" \
  --prediction-dir "$NSD_PRED" --output-dir "$NSD_OUT" \
  --sizes 10 50 100 200 300 500 800 --repeats 100

echo "ensemble pipeline complete"
