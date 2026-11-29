#!/usr/bin/env bash
# v1 individual grid: full-data model per subject x main ROI.
#   bash run_v1_individual_grid.sh [scope] [variant] [gpu]
set -euo pipefail
SCOPE="${1:-main}"
VARIANT="${2:-all_nc20}"
GPU="${3:-0}"
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
PREPARE="code/mycode/data_prep/prepare_laion_voxelz_v1.py"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
DATA="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/$VARIANT/main/roi_responses"
UNITS="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/analysis_units"
OUT="$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE/individual20k"
TRAIN="code/mycode/experiments/exp_scratch_model.py"
CHECK="code/mycode/experiments/check_training_outputs.py"
NOTEST="code/mycode/experiments/write_not_estimated.py"
mkdir -p "$OUT"
"$PY" "$PREPARE" --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  >/dev/null
for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
  "$PY" "$NOTEST" --analysis-units "$UNITS/$subject.csv" --out-dir "$OUT" --subject "$subject"
  for roi in V1v FFA1 EBA PPA; do
    set +e
    "$PY" "$CHECK" --kind individual --subject "$subject" --roi "$roi" \
      --out-dir "$OUT" --analysis-units "$UNITS/$subject.csv" --response-dir "$DATA"
    status=$?
    set -e
    case "$status" in
      0) continue ;;
      20) echo "hard failure: $subject $roi" >&2; exit 1 ;;
    esac
    "$PY" "$TRAIN" --subject "$subject" --roi "$roi" --init imagenet \
      --train_sizes full --gpu "$GPU" --response_dir "$DATA" \
      --out_dir "$OUT" --save_ckpt \
      >>"$OUT/log_${subject}_${roi}_imagenet.log" 2>&1
  done
done
echo "individual grid complete"
