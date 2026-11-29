#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash run_face_biggan_manual.sh [options]

Options:
  --stage rank|generate|all   Pipeline stage (default: all)
  --gpu N                     Physical GPU index (default: 0)
  --shard N                   Shard index (default: 0)
  --nshards N                 Number of independent shards (default: 1)
  --subject SUBJECT           Optional subject filter
  --roi ROI                   Optional ROI filter: OFA, FFA1, or FFA2
  --resume                    Resume an interrupted matching run
  --run-tag TAG               Output suffix (default: nonholdout_norm)
  --analysis-root DIR         Face-ensemble analysis root (default: v1 face results)
  -h, --help                  Show this help

Examples:
  # Check all required files and corrected weights without starting BigGAN.
  bash run_face_biggan_manual.sh --stage preflight

  # One GPU, all 15 subject-by-ROI tasks.
  bash run_face_biggan_manual.sh --stage all --gpu 0

  # Two GPUs: run these commands in separate VSCode terminals.
  bash run_face_biggan_manual.sh --stage all --gpu 0 --shard 0 --nshards 2
  bash run_face_biggan_manual.sh --stage all --gpu 1 --shard 1 --nshards 2
EOF
}

STAGE="all"
GPU="0"
SHARD="0"
NSHARDS="1"
SUBJECT=""
ROI=""
RESUME=0
RUN_TAG="nonholdout_norm"
RANK_BATCH_SIZE="${RANK_BATCH_SIZE:-8}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="${2:?missing --stage value}"; shift 2 ;;
    --gpu) GPU="${2:?missing --gpu value}"; shift 2 ;;
    --shard) SHARD="${2:?missing --shard value}"; shift 2 ;;
    --nshards) NSHARDS="${2:?missing --nshards value}"; shift 2 ;;
    --subject) SUBJECT="${2:?missing --subject value}"; shift 2 ;;
    --roi) ROI="${2:?missing --roi value}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --run-tag) RUN_TAG="${2:?missing --run-tag value}"; shift 2 ;;
    --analysis-root) ANALYSIS_ROOT_ARG="${2:?missing --analysis-root value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

ROOT="${REVISION_ROOT:-$HOME/projects/revision}"
PY="$ROOT/envs/biggan/bin/python"
TASKS=()
SUBJECTS=(sub-01 sub-03 sub-05 sub-06 sub-07)
ROIS=(OFA FFA1 FFA2)

for current_subject in "${SUBJECTS[@]}"; do
  [[ -z "$SUBJECT" || "$SUBJECT" == "$current_subject" ]] || continue
  for current_roi in "${ROIS[@]}"; do
    [[ -z "$ROI" || "$ROI" == "$current_roi" ]] || continue
    TASKS+=("$current_subject:$current_roi")
  done
done

[[ ${#TASKS[@]} -gt 0 ]] || {
  echo "No tasks matched the requested subject/ROI filters." >&2
  exit 2
}

cd "$ROOT"
export PYTORCH_PRETRAINED_BIGGAN_CACHE="$ROOT/models/biggan_cache"
export CUDA_VISIBLE_DEVICES="$GPU"

if [[ "$STAGE" == "preflight" ]]; then
  ANALYSIS_ROOT="${ANALYSIS_ROOT_ARG:-$ROOT/results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm}"
"$PY" code/mycode/biggan/preflight_biggan.py --project-root "$ROOT" --analysis-root "$ANALYSIS_ROOT"
  exit 0
fi

[[ -x "$PY" ]] || {
  echo "BigGAN Python environment not found: $PY" >&2
  exit 1
}
[[ "$STAGE" == "rank" || "$STAGE" == "generate" || "$STAGE" == "all" ]] || {
  echo "Invalid stage: $STAGE" >&2
  exit 2
}

ANALYSIS_ROOT="${ANALYSIS_ROOT_ARG:-$ROOT/results/laion_voxelz_v1/face/nsd_to_laion_face_ensemble_session_z_nonholdout_norm}"
"$PY" code/mycode/biggan/preflight_biggan.py --project-root "$ROOT" --analysis-root "$ANALYSIS_ROOT"

LOG_DIR="$ROOT/logs/biggan_manual_$RUN_TAG"

RANK_ROOT="$ANALYSIS_ROOT/class_rankings_$RUN_TAG"
OUTPUT_ROOT="$ANALYSIS_ROOT/generated_$RUN_TAG"
FIT_ROOT="$ANALYSIS_ROOT/fits"
mkdir -p "$LOG_DIR" "$RANK_ROOT" "$OUTPUT_ROOT"

resume_args=()
[[ "$RESUME" -eq 1 ]] && resume_args+=(--resume)

index=0
for task in "${TASKS[@]}"; do
  if (( index % NSHARDS != SHARD )); then
    index=$((index + 1))
    continue
  fi

  current_subject="${task%%:*}"
  current_roi="${task##*:}"
  fit_path="$FIT_ROOT/${current_subject}_face_ensemble.npz"
  ranking_dir="$RANK_ROOT/${current_subject}_${current_roi}"
  output_dir="$OUTPUT_ROOT/${current_subject}_${current_roi}"
  log_file="$LOG_DIR/${current_subject}_${current_roi}.log"

  echo "[$(date '+%F %T')] START rank $current_subject/$current_roi" | tee -a "$log_file"
  if [[ "$STAGE" == "rank" || "$STAGE" == "all" ]]; then
    "$PY" code/mycode/biggan/rank_biggan_classes.py \
      --project-root "$ROOT" \
      --subject "$current_subject" \
      --roi "$current_roi" \
      --device cuda:0 \
      --n-noise 100 \
      --batch-size "$RANK_BATCH_SIZE" \
      --truncation 0.1 \
      --seed 0 \
      --fit-path "$fit_path" \
      --output-dir "$ranking_dir" \
      "${resume_args[@]}" 2>&1 | tee -a "$log_file"
  fi

  if [[ "$STAGE" == "generate" || "$STAGE" == "all" ]]; then
    echo "[$(date '+%F %T')] START generate $current_subject/$current_roi" | tee -a "$log_file"
    "$PY" code/mycode/biggan/generate_top10.py \
      --project-root "$ROOT" \
      --subject "$current_subject" \
      --roi "$current_roi" \
      --device cuda:0 \
      --steps 1000 \
      --lr 0.01 \
      --weight-decay 0.001 \
      --truncation 0.1 \
      --seed 0 \
      --class-batch-size 1 \
      --fit-path "$fit_path" \
      --ranking-dir "$ranking_dir" \
      --output-dir "$output_dir" \
      "${resume_args[@]}" 2>&1 | tee -a "$log_file"
  fi

  echo "[$(date '+%F %T')] DONE $current_subject/$current_roi" | tee -a "$log_file"
  index=$((index + 1))
done

echo "[$(date '+%F %T')] shard $SHARD/$NSHARDS complete"
