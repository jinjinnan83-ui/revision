#!/usr/bin/env bash
# v1 n=300 robustness repeats (Scratch/Finetuned share the subset seed).
#   bash run_v1_isc_repeats.sh [scope] [shard] [nshards]
set -euo pipefail
SCOPE="${1:-main}"
SHARD="${2:-0}"
NSHARDS="${3:-1}"
VARIANT="${4:-all_nc20}"
if [ "$SCOPE" != "main" ]; then
  echo "run_v1_isc_repeats.sh currently supports only scope=main" >&2
  exit 2
fi
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
"$PY" code/mycode/data_prep/prepare_laion_voxelz_v1.py \
  --subject sub-01 --stage manifest --select main \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  >/dev/null
"$PY" code/mycode/experiments/run_isc_training_repeats_v1.py \
  --project-root "$HOME/projects/revision" \
  --data-root "$HOME/projects/revision/data/laion_voxelz_v1/$SCOPE" \
  --results-root "$HOME/projects/revision/results/laion_voxelz_v1/$SCOPE" \
  --variant "$VARIANT" \
  --repeats 5 --base-seed 0 --epochs 100 \
  --shard "$SHARD" --nshards "$NSHARDS"
if [ "$SHARD" -eq 0 ] && [ "$NSHARDS" -eq 1 ]; then
  bash code/mycode/experiments/run_v1_isc_repeat_analysis.sh \
    "$SCOPE" "$VARIANT" "${GPU:-0}"
fi
echo "ISC repeats complete"
