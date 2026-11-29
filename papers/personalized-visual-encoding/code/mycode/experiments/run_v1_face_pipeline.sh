#!/usr/bin/env bash
# v1 face pipeline: NSD->LAION face ensembles, Fig 5, BigGAN generation.
#   bash run_v1_face_pipeline.sh [variant] [biggan_stage]
#
# Requires the face responses built with:
#   run_laion_voxelz_v1.sh ... face   (scope root data/laion_voxelz_v1/face)
set -euo pipefail
VARIANT="${1:-all_nc20}"
BIGGAN_STAGE="${2:-all}"
cd "$HOME/projects/revision"
PY="${PY:-$HOME/pytorch/bin/python}"
DATA="$HOME/projects/revision/data/laion_voxelz_v1/face/$VARIANT/face/roi_responses"
UNITS="$HOME/projects/revision/data/laion_voxelz_v1/face/analysis_units"
RES="$HOME/projects/revision/results/laion_voxelz_v1/face"
FITS_ROOT="$RES/nsd_to_laion_face_ensemble"
NORM_ROOT="$RES/nsd_to_laion_face_ensemble_session_z_nonholdout_norm"
GENERATED_LABELS="${GENERATED_LABELS:-$NORM_ROOT/generated_face_labels.csv}"
if [ -z "${GATE_RESULT:-}" ] || [ ! -f "$GATE_RESULT" ]; then
  echo "GATE_RESULT=<gate1b_result.json> is required" >&2
  exit 2
fi
"$PY" code/mycode/data_prep/prepare_laion_voxelz_v1.py \
  --subject sub-01 --stage manifest --select face \
  --gate-result "$GATE_RESULT" \
  --out-root "$HOME/projects/revision/data/laion_voxelz_v1/face" \
  >/dev/null
mkdir -p "$RES/figures"
"$PY" code/mycode/experiments/check_face_complete_v1.py \
  --analysis-units "$UNITS"

echo "[v1-face] real animal-human t"
"$PY" code/mycode/experiments/compute_face_t_v1.py \
  --response-dir "$DATA" --already-normalized \
  --analysis-units "$UNITS" \
  --output "$RES/real_t_session_z.csv"
"$PY" -c "import sys; sys.path.insert(0,'code/mycode/experiments'); import v1_analysis; v1_analysis.PROJECT=__import__('pathlib').Path('$PWD'); v1_analysis.write_analysis_manifest(__import__('pathlib').Path('$RES'), __import__('pathlib').Path('code/mycode/experiments/compute_face_t_v1.py'), scope='face', variant='$VARIANT', seed=20261119)"

echo "[v1-face] OLS ensemble from NSD sources"
"$PY" code/mycode/experiments/fit_face_ensemble_v1.py \
  --project-root "$HOME/projects/revision" \
  --response-dir "$DATA" \
  --analysis-units "$UNITS" \
  --output-dir "$FITS_ROOT"

echo "[v1-face] refit with non-holdout normalization already applied"
"$PY" code/mycode/experiments/refit_face_ensemble_v1.py \
  --response-dir "$DATA" --already-normalized \
  --analysis-units "$UNITS" \
  --source-root "$FITS_ROOT" \
  --output-dir "$NORM_ROOT"

echo "[v1-face] BigGAN ranking/generation"
bash code/mycode/biggan/run_face_biggan_manual.sh \
  --stage "$BIGGAN_STAGE" --analysis-root "$NORM_ROOT" --gpu "${GPU:-0}"

if [ "$BIGGAN_STAGE" = "all" ]; then
  echo "[v1-face] aggregate manually labeled generated images"
  "$PY" code/mycode/experiments/make_generated_preference_counts_v1.py \
    --generated-dir "$NORM_ROOT/generated_nonholdout_norm" \
    --labels "$GENERATED_LABELS" \
    --output "$NORM_ROOT/generated_preference_counts.csv"

  echo "[v1-face] Figure 5"
  "$PY" code/mycode/experiments/make_fig5_v1.py \
    --scope face --analysis-dir "$NORM_ROOT" --out-dir "$RES/figures"
fi
echo "face pipeline complete"
