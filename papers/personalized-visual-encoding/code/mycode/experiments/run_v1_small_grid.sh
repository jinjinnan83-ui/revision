#!/usr/bin/env bash
# v1 small-data grid: scratch or finetuned, 10 sizes.
#   bash run_v1_small_grid.sh scratch|finetuned [scope] [variant] [gpu]
set -euo pipefail
FAMILY="${1:?scratch|finetuned}"
SCOPE="${2:-main}"
VARIANT="${3:-all_nc20}"
GPU="${4:-0}"
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
PREPARE="code/mycode/data_prep/prepare_laion_voxelz_v1.py"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
DATA="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/$VARIANT/main/roi_responses"
UNITS="$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE/analysis_units"
BASE="$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE"
OUT="$BASE/${FAMILY}_model"
READOUT="$BASE/individual20k"
SIZES="10,50,100,200,300,400,500,600,700,800"
CHECK="code/mycode/experiments/check_training_outputs.py"
NOTEST="code/mycode/experiments/write_not_estimated.py"
if [ "$FAMILY" = "scratch" ]; then
  TRAIN="code/mycode/experiments/exp_scratch_model.py"
  KIND=scratch
else
  TRAIN="code/mycode/experiments/exp_finetuned_model.py"
  KIND=finetuned
fi
mkdir -p "$OUT"
"$PY" "$PREPARE" --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  >/dev/null
for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
  "$PY" "$NOTEST" --analysis-units "$UNITS/$subject.csv" --out-dir "$OUT" --subject "$subject"
  for roi in V1v FFA1 EBA PPA; do
    set +e
    "$PY" "$CHECK" --kind "$KIND" --subject "$subject" --roi "$roi" \
      --out-dir "$OUT" --analysis-units "$UNITS/$subject.csv" --response-dir "$DATA"
    status=$?
    set -e
    case "$status" in
      0) continue ;;
      20) echo "hard failure: $subject $roi" >&2; exit 1 ;;
    esac
    extra=()
    if [ "$KIND" = "finetuned" ]; then
      extra+=(--readout_source "$READOUT")
    fi
    "$PY" "$TRAIN" --subject "$subject" --roi "$roi" --init imagenet \
      --train_sizes "$SIZES" --gpu "$GPU" --response_dir "$DATA" \
      --out_dir "$OUT" "${extra[@]}" \
      >>"$OUT/log_${subject}_${roi}_${KIND}.log" 2>&1
  done
done
echo "$FAMILY grid complete"
