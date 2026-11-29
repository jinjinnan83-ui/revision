#!/usr/bin/env bash
# Predict and analyze the five n=300 ISC repeats, then aggregate them.
set -euo pipefail
SCOPE="${1:-main}"
VARIANT="${2:-all_nc20}"
GPU="${3:-0}"
if [ "$SCOPE" != "main" ]; then
  echo "run_v1_isc_repeat_analysis.sh currently supports only scope=main" >&2
  exit 2
fi
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
RES="$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE"
DATA="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE"
REPEATS_ROOT="$RES/isc_training_repeats"
OUT="$RES/isc"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
"$PY" code/mycode/data_prep/prepare_laion_voxelz_v1.py \
  --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  >/dev/null
"$PY" code/mycode/experiments/check_isc_repeats_v1.py \
  --repeat-root "$REPEATS_ROOT" \
  --analysis-units "$DATA/analysis_units" --repeats 5

for repeat in 0 1 2 3 4; do
  "$PY" code/mycode/experiments/gen_laion_isc_predictions_v1.py \
    --scope "$SCOPE" --variant "$VARIANT" --train-size 300 \
    --repeat "$repeat" --gpu "$GPU" \
    --analysis-units "$DATA/analysis_units"
  "$PY" code/mycode/experiments/analyze_laion_isc_v1.py \
    --scope "$SCOPE" --variant "$VARIANT" --train-size 300 \
    --analysis-units "$DATA/analysis_units" \
    --prediction-dir "$REPEATS_ROOT/rep_$(printf '%03d' "$repeat")/isc_predictions" \
    --output-dir "$REPEATS_ROOT/rep_$(printf '%03d' "$repeat")/isc_analysis" \
    --permutations 10000 --bootstrap 5000 --seed 20261119
done

"$PY" code/mycode/experiments/summarize_laion_isc_repeats_v1.py \
  --repeat-root "$REPEATS_ROOT" --repeats 5 --out-dir "$OUT"
echo "ISC repeat prediction/analysis complete"
