#!/usr/bin/env bash
# Gate 1b: build sub-01 / main:V1v under the final v2 contract, train V1v once,
# and write an immutable gate1b_result.json.
#
#   bash code/mycode/data_prep/run_gate1b_minipilot.sh [--force-train]
#
# The gate runs in a fresh manifest-scoped namespace:
#   results/laion_voxelz_v1/gate1b/<variant>-<manifest12>-<prep8>-<train8>-<gate8>/
# A directory with a different manifest is never reused.
set -euo pipefail

FORCE=false
if [ "${1:-}" = "--force-train" ]; then
  FORCE=true
fi

cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
SCRIPT_PY="${SCRIPT_PY:-python3}"
PREPARE="code/mycode/data_prep/prepare_laion_voxelz_v1.py"
AUDIT="code/mycode/data_prep/audit_laion_voxelz_v1.py"
TRAIN="code/mycode/experiments/exp_scratch_model.py"
GATE_CHECK="code/mycode/data_prep/gate1b_check.py"
SELECT="main:V1v"
VARIANT="all_nc20"
ASSET_SUBJECTS="sub-01"
PROJECT_ROOT="$HOME/projects/revision"
GATE_BASE="$PROJECT_ROOT/results/laion_voxelz_v1/gate1b"
mkdir -p "$GATE_BASE"
TMP_ROOT="$(mktemp -d "$PROJECT_ROOT/results/laion_voxelz_v1/.gate1b_manifest_tmp.XXXXXX")"
trap 'rm -rf -- "$TMP_ROOT"' EXIT

manifest_field() {
  "$SCRIPT_PY" - "$1" "$2" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
print(payload[sys.argv[2]])
PY
}

"$PY" "$PREPARE" --subject sub-01 --stage manifest --select "$SELECT" \
  --asset-subjects "$ASSET_SUBJECTS" --out-root "$TMP_ROOT" >/dev/null
MANIFEST=$(manifest_field "$TMP_ROOT/run_manifest.json" manifest_sha256)
PREP=$(manifest_field "$TMP_ROOT/run_manifest.json" prep_code_sha256)
TRAIN_HASH=$(manifest_field "$TMP_ROOT/run_manifest.json" train_code_sha256)
GATE_HASH=$(manifest_field "$TMP_ROOT/run_manifest.json" gate_code_sha256)
GATE_ROOT="$GATE_BASE/${VARIANT}-${MANIFEST:0:12}-${PREP:0:8}-${TRAIN_HASH:0:8}-${GATE_HASH:0:8}"
DATA_ROOT="$GATE_ROOT/data"
TRAIN_DIR="$GATE_ROOT/results/training"

if [ -d "$GATE_ROOT" ]; then
  REUSE=false
  if [ -f "$GATE_ROOT/gate1b_result.json" ]; then
    read -r EXISTING_MANIFEST EXISTING_PASSED < <("$SCRIPT_PY" - "$GATE_ROOT/gate1b_result.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
print(payload.get("manifest_sha256", ""), payload.get("passed", False))
PY
)
    if [ "$EXISTING_MANIFEST" = "$MANIFEST" ] && [ "$EXISTING_PASSED" = "True" ] && [ "$FORCE" = false ]; then
      REUSE=true
    fi
  fi
  if [ "$REUSE" = true ]; then
    echo "[gate1b] revalidating recorded PASS for manifest $MANIFEST"
    if "$PY" "$GATE_CHECK" --gate-root "$GATE_ROOT" --subject sub-01 \
      --target "$SELECT" --variant "$VARIANT" --training-dir "$TRAIN_DIR"; then
      echo "[gate1b] PASS already recorded and evidence verified: $MANIFEST"
      echo "[gate1b] $GATE_ROOT/gate1b_result.json"
      exit 0
    fi
    echo "[gate1b] prior PASS evidence is no longer valid; starting a new retry" >&2
  fi
  # Failed, incomplete or forced attempts never overwrite an existing run.
  GATE_ROOT="${GATE_ROOT}-retry$(date +%s)-$$"
  DATA_ROOT="$GATE_ROOT/data"
  TRAIN_DIR="$GATE_ROOT/results/training"
  echo "[gate1b] previous attempt not reusable; new attempt $GATE_ROOT"
fi

mkdir -p "$DATA_ROOT" "$TRAIN_DIR"
"$PY" "$PREPARE" --subject sub-01 --stage manifest --select "$SELECT" \
  --asset-subjects "$ASSET_SUBJECTS" --out-root "$DATA_ROOT" >/dev/null
WRITTEN=$("$SCRIPT_PY" - "$DATA_ROOT/run_manifest.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["manifest_sha256"])
PY
)
if [ "$WRITTEN" != "$MANIFEST" ]; then
  echo "[gate1b] manifest mismatch between temporary and gate roots" >&2
  exit 1
fi

echo "[gate1b] 1/5 scan sub-01 (main:V1v)"
"$PY" "$PREPARE" --subject sub-01 --stage scan --select "$SELECT" \
  --asset-subjects "$ASSET_SUBJECTS" --out-root "$DATA_ROOT" \
  >"$GATE_ROOT/log_scan.txt" 2>&1
echo "[gate1b] 2/5 freeze support"
"$PY" "$PREPARE" --subject sub-01 --stage freeze --select "$SELECT" \
  --asset-subjects "$ASSET_SUBJECTS" --out-root "$DATA_ROOT" \
  >>"$GATE_ROOT/log_scan.txt" 2>&1
echo "[gate1b] 3/5 responses"
"$PY" "$PREPARE" --subject sub-01 --stage responses --select "$SELECT" \
  --variant "$VARIANT" --asset-subjects "$ASSET_SUBJECTS" \
  --out-root "$DATA_ROOT" >>"$GATE_ROOT/log_scan.txt" 2>&1
echo "[gate1b] 4/5 independent audit"
"$PY" "$AUDIT" --subject sub-01 --select "$SELECT" --variant "$VARIANT" \
  --out-root "$DATA_ROOT"

echo "[gate1b] 5/5 training V1v full model"
"$PY" "$TRAIN" \
  --subject sub-01 --roi V1v --init imagenet \
  --train_sizes full --gpu "${GPU:-0}" \
  --response_dir "$DATA_ROOT/$VARIANT/main/roi_responses" \
  --out_dir "$TRAIN_DIR" --save_ckpt \
  >"$GATE_ROOT/log_train.txt" 2>&1

"$PY" "$GATE_CHECK" --gate-root "$GATE_ROOT" --subject sub-01 \
  --target "$SELECT" --variant "$VARIANT" --training-dir "$TRAIN_DIR"

echo "[gate1b] PASS"
echo "[gate1b] $GATE_ROOT/gate1b_result.json"
