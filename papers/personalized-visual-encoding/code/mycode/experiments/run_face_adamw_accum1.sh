#!/usr/bin/env bash
# Train the missing face ROIs and use the matching NSD FFA1 models for Figure 5.
set -euo pipefail
root="$HOME/projects/revision"
nsd="${1:?pass the main NSD AdamW output directory}"
out="${2:?pass a new face output directory}"
python="$HOME/pytorch/bin/python"
trainer="$nsd/train_nsd_individual_source.py"
prepared="$root/data/nsd_preprocessed_face_rois/nsddata"
data="$root/data/laion_voxelz_v1/face"
responses="$data/all_nc20/face/roi_responses"
fit="$out/face_ensemble"
normalized="$out/nonholdout"
tag="adamw_accum1_20261123"
cd "$root"
mkdir -p "$out/logs"
export OMP_NUM_THREADS=1
export NSD_FACE_CHECKPOINT_ROOT="$out/checkpoints"
export REVISION_PROJECT="$root"

echo "Waiting for the two NSD main-grid workers"
for gpu in 0 1; do
    pid=$(cat "$nsd/logs/gpu$gpu.pid")
    while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid" | cut -c1)" != Z ]]; do
        sleep 30
    done
done

for subject in {1..8}; do
    ffa1="$nsd/checkpoints/S$subject/FFA1"
    test -s "$nsd/results/S${subject}_FFA1.csv"
    test -s "$ffa1/best_resnet50_FFA1_individual_linear.pth.tar"
    mkdir -p "$NSD_FACE_CHECKPOINT_ROOT/S$subject"
    ln -s "$ffa1" "$NSD_FACE_CHECKPOINT_ROOT/S$subject/FFA1"
    for suffix in splits.npz train_responses.npy val_responses.npy test_responses.npy; do
        test -s "$prepared/S${subject}_$suffix"
    done
done

while ! nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
    awk '$1 >= 7500 { usable++ } END { exit !(NR == 2 && usable == 2) }'; do
    echo "Waiting for GPU memory on turing"
    sleep 60
done

train_shard() {
    local gpu=$1
    shift
    "$python" -u "$trainer" --optimizer adamw --accum 1 \
        --subjects "$@" --rois OFA FFA2 --gpu "$gpu" \
        --prepared-dir "$prepared" --output-dir "$out" > "$out/logs/nsd_face_gpu$gpu.log" 2>&1
}
wait_pair() {
    local status=0
    wait "$1" || status=1
    wait "$2" || status=1
    return "$status"
}

echo "Training 16 NSD OFA and FFA2 source models"
train_shard 0 1 3 5 7 & first=$!
train_shard 1 2 4 6 8 & second=$!
wait_pair "$first" "$second"

for subject in {1..8}; do
    for roi in OFA FFA2; do
        test -s "$out/results/S${subject}_$roi.csv"
    done
done
find -L "$NSD_FACE_CHECKPOINT_ROOT" -type f -name 'best_resnet50_*_individual_linear.pth.tar' \
    -print0 | sort -z | xargs -0 sha256sum > "$out/logs/source_checkpoint_sha256.txt"
test "$(wc -l < "$out/logs/source_checkpoint_sha256.txt")" -eq 24

echo "Fitting LAION face ensembles against the frozen face responses"
"$python" -u code/mycode/experiments/fit_face_ensemble_v1.py --project-root "$root" \
    --response-dir "$responses" --analysis-units "$data/analysis_units" \
    --output-dir "$fit" --device cuda:0 > "$out/logs/fit.log" 2>&1
"$python" -u code/mycode/experiments/refit_face_ensemble_v1.py --response-dir "$responses" \
    --analysis-units "$data/analysis_units" --already-normalized --source-root "$fit" \
    --output-dir "$normalized" > "$out/logs/refit.log" 2>&1
cp "$fit/run_metadata.json" "$out/logs/fit_run_metadata.json"

echo "Ranking and generating 150 BigGAN images"
for gpu in 0 1; do
    bash code/mycode/biggan/run_face_biggan_manual.sh --stage all --analysis-root "$normalized" \
        --run-tag "$tag" --gpu "$gpu" --shard "$gpu" --nshards 2 \
        > "$out/logs/biggan_gpu$gpu.log" 2>&1 &
    if [[ "$gpu" = 0 ]]; then first=$!; else second=$!; fi
done
wait_pair "$first" "$second"
generated="$normalized/generated_$tag"
test "$(find "$generated" -name best_image.png | wc -l)" -eq 150
"$python" -u code/mycode/experiments/make_biggan_label_review.py --generated-dir "$generated" \
    --output-dir "$out/label_review" > "$out/logs/label_review.log" 2>&1
date -Is > "$out/logs/READY_FOR_LABEL_VERIFICATION"
