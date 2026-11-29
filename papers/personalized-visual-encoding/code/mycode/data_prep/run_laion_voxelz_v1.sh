#!/usr/bin/env bash
# Build the LAION voxel-z v1 responses for all five participants.
#
#   GATE_RESULT=results/.../gate1b_result.json \
#     bash code/mycode/data_prep/run_laion_voxelz_v1.sh manifest main
#   GATE_RESULT=... run_laion_voxelz_v1.sh scan main
#   GATE_RESULT=... run_laion_voxelz_v1.sh freeze main all_nc20
#   GATE_RESULT=... run_laion_voxelz_v1.sh responses main all_nc20
#   GATE_RESULT=... run_laion_voxelz_v1.sh audit main all_nc20
#   GATE_RESULT=... run_laion_voxelz_v1.sh all main all_nc20
#
# Every background job is awaited individually; a failing participant stops the
# stage with a non-zero exit code instead of being swallowed by a bare `wait`.
set -euo pipefail

STAGE="${1:?stage: manifest|scan|freeze|responses|audit|all}"
SELECT="${2:?scope: main|face|all|main:V1v,...}"
VARIANT="${3:-all_nc20}"
PARALLEL="${4:-2}"

cd "$HOME/projects/revision"
if [[ "${GATE_RESULT:-}" != /* && -n "${GATE_RESULT:-}" ]]; then
  GATE_RESULT="$PWD/$GATE_RESULT"
fi
if [[ ! "${PARALLEL}" =~ ^[1-5]$ ]]; then
  echo "[voxelz-v1] PARALLEL must be an integer from 1 to 5" >&2
  exit 2
fi
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "${GATE_RESULT}" ]; then
  echo "[voxelz-v1] formal production requires GATE_RESULT=<gate1b_result.json>" >&2
  exit 2
fi

PY="${PY:-$HOME/pytorch/bin/python}"
PREPARE="code/mycode/data_prep/prepare_laion_voxelz_v1.py"
AUDIT="code/mycode/data_prep/audit_laion_voxelz_v1.py"
BASE_OUT="$HOME/projects/revision/data/laion_voxelz_v1"
SCOPE_KEY="$(echo "$SELECT" | tr ':,' '__')"
OUT="$BASE_OUT/$SCOPE_KEY"
SUBJECTS=(sub-01 sub-03 sub-05 sub-06 sub-07)
VARIANTS="all_nc20,all_nc10,all_nc0,pool_nc20"
mkdir -p "$OUT/logs"
echo "[voxelz-v1] scope=$SELECT out-root=$OUT"
PIDS=()
GATE_ARGS=(--gate-result "$GATE_RESULT")

run_subject() {
  local stage="$1" subject="$2"
  "$PY" "$PREPARE" \
    --subject "$subject" \
    --stage "$stage" \
    --select "$SELECT" \
    --variant "$VARIANT" \
    --variants "$VARIANTS" \
    --out-root "$OUT" \
    "${GATE_ARGS[@]}" \
    >"$OUT/logs/${subject}_${stage}.log" 2>&1
}

wait_batch() {
  local rc=0 pid
  if [ "${#PIDS[@]}" -gt 0 ]; then
    for pid in "${PIDS[@]}"; do
      wait "$pid" || rc=1
    done
  fi
  PIDS=()
  if [ "$rc" -ne 0 ]; then
    echo "[voxelz-v1] at least one participant failed in ${STAGE}" >&2
    exit 1
  fi
}

dispatch() {
  local stage="$1" subject
  PIDS=()
  for subject in "${SUBJECTS[@]}"; do
    run_subject "$stage" "$subject" &
    PIDS+=("$!")
    if [ "${#PIDS[@]}" -ge "$PARALLEL" ]; then
      wait_batch
    fi
  done
  wait_batch
}

run_manifest() {
  "$PY" "$PREPARE" --subject sub-01 --stage manifest --select "$SELECT" \
    --out-root "$OUT" "${GATE_ARGS[@]}" >"$OUT/logs/manifest.log" 2>&1
  echo "[voxelz-v1] manifest -> $OUT/run_manifest.json"
}

case "$STAGE" in
  manifest)
    run_manifest
    ;;
  scan)
    dispatch scan
    ;;
  freeze)
    dispatch freeze
    ;;
  responses)
    dispatch responses
    ;;
  audit)
    failures=0
    for subject in "${SUBJECTS[@]}"; do
      if ! "$PY" "$AUDIT" --subject "$subject" --select "$SELECT" \
          --variant "$VARIANT" --out-root "$OUT" \
          >"$OUT/logs/${subject}_audit_${VARIANT}.log" 2>&1; then
        failures=$((failures + 1))
      fi
    done
    if [ "$failures" -ne 0 ]; then
      echo "[voxelz-v1] audit hard failures: $failures participant(s)" >&2
      exit 1
    fi
    ;;
  all)
    run_manifest
    dispatch scan
    dispatch freeze
    dispatch responses
    failures=0
    for subject in "${SUBJECTS[@]}"; do
      if ! "$PY" "$AUDIT" --subject "$subject" --select "$SELECT" \
          --variant "$VARIANT" --out-root "$OUT" \
          >"$OUT/logs/${subject}_audit_${VARIANT}.log" 2>&1; then
        failures=$((failures + 1))
      fi
    done
    if [ "$failures" -ne 0 ]; then
      echo "[voxelz-v1] audit hard failures: $failures participant(s)" >&2
      exit 1
    fi
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

echo "[voxelz-v1] ${STAGE} ${SELECT} ${VARIANT} complete $(date '+%F %T')"
