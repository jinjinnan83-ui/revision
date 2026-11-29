#!/usr/bin/env bash
# Run one of two disjoint LAION 300-presentation robustness shards.
set -euo pipefail
cd "$HOME/projects/revision"
root="$PWD"
gpu="${1:?pass GPU/shard 0 or 1}"
main="${2:?pass the LAION main AdamW result directory}"
wait_pid="${3:?pass the active job PID on this GPU, or 0}"
[[ "$gpu" == 0 || "$gpu" == 1 ]]
out="$main/robustness_300"
data="$root/data/laion_voxelz_v1/main"
export OMP_NUM_THREADS=1
export PYTHONPATH="$root/code/mycode:$root/code/mycode/experiments${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/pytorch/bin/python"
mkdir -p "$out/logs"
test -s "$main/logs/COMPLETE"
test -s "$main/run_manifest.json"
echo "Waiting for GPU $gpu and preceding job PID $wait_pid"
while [[ "$wait_pid" != 0 ]] && ps -p "$wait_pid" -o stat= | grep -q '^[^Z]'; do sleep 30; done
while ! nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits |
    awk '$1 >= 7200 {ready=1} END{exit !ready}'; do sleep 60; done

for seed in 20261124 20261125 20261126 20261127 20261128; do
    index=0
    for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
        for roi in V1v FFA1 EBA PPA; do
            if (( index++ % 2 != gpu )); then continue; fi
            for family in scratch finetuned; do
                extra=()
                result_tag=imagenet
                if [[ "$family" == finetuned ]]; then
                    extra=(--readout_source "$main/individual20k")
                    result_tag=finetuned
                fi
                dest="$out/seed_$seed/$family"
                csv="$dest/res_${subject}_${roi}_$result_tag.csv"
                checkpoint="$dest/ckpt_${subject}_${roi}_$result_tag.pt"
                if [[ -s "$csv" && -s "$checkpoint" ]]; then continue; fi
                echo "$(date -Is) $family $subject $roi subset_seed=$seed"
                "$python" -u "$main/code/exp_${family}_model.py" --optimizer adamw --accum 1 \
                    --batch_size 32 --init imagenet --seed 0 --subset_seed "$seed" --train_sizes 300 \
                    --subject "$subject" --roi "$roi" --gpu "$gpu" \
                    --response_dir "$data/all_nc20/main/roi_responses" --out_dir "$dest" \
                    --save_ckpt "${extra[@]}" > "$out/logs/${family}_${subject}_${roi}_$seed.log" 2>&1
                test -s "$csv"
                test -s "$checkpoint"
            done
        done
    done
done
date -Is > "$out/logs/COMPLETE_gpu$gpu"
