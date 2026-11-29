#!/usr/bin/env bash
set -euo pipefail
root="$1"
gpu="$2"
cd "$root"
export PYTHONPATH="$root/code/mycode:$root/code/mycode/experiments"
export OMP_NUM_THREADS=1
python="$HOME/pytorch/bin/python"
laion="$root/results/laion_voxelz_v1/main_adamw_accum1_20261123"
nsd="$root/results/nsd_individual20k_adamw_accum1_20261123"
out="$root/results/isc_primary_300_recovery"
mkdir -p "$out/logs"
exec 9>"$out/logs/gpu$gpu.lock"
flock -n 9

for method in scratch finetuned; do
    index=0
    extra=()
    if [[ "$method" == finetuned ]]; then extra=(--readout_source "$laion/individual20k"); fi
    for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
        for roi in V1v FFA1 EBA PPA; do
            shard=$(( index % 2 ))
            index=$(( index + 1 ))
            if (( shard != gpu )); then continue; fi
            "$python" -u "$laion/code/exp_"$method"_model.py" --optimizer adamw --accum 1 \
                --subject "$subject" --roi "$roi" --init imagenet --train_sizes 300 \
                --gpu "$gpu" --response_dir "$root/data/laion_voxelz_v1/main/all_nc20/main/roi_responses" \
                --out_dir "$out/laion/$method" --save_ckpt "${extra[@]}" \
                >"$out/logs/laion_${method}_${subject}_$roi.log" 2>&1
        done
    done
done

if (( gpu == 0 )); then subjects=(1 3 5 7); else subjects=(2 4 6 8); fi
"$python" -u "$root/code/mycode/experiments/train_nsd_small_data_paper.py" \
    --subjects "${subjects[@]}" --methods scratch --sizes 300 --gpu "$gpu" --save-predictions \
    --individual-checkpoint-root "$nsd/checkpoints" --output-root "$out/nsd" \
    >"$out/logs/nsd_scratch_gpu$gpu.log" 2>&1
date -Is >"$out/logs/gpu$gpu.complete"
