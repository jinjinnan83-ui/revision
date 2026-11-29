#!/usr/bin/env bash
# Run the LAION v1 main grid against existing frozen responses.
set -euo pipefail
root="$HOME/projects/revision"
python="$HOME/pytorch/bin/python"
out="${1:?pass a new output directory under results/laion_voxelz_v1}"
wait_dir="${2:-}"
cd "$root"

data="$root/data/laion_voxelz_v1/main"
responses="$data/all_nc20/main/roi_responses"
units="$data/analysis_units"
manifest="$data/run_manifest.json"
source="$root/code/mycode/experiments"
export PYTHONPATH="$root/code/mycode:$source${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
if [[ -e "$out/run_manifest.json" ]]; then
    echo "Existing run found: $out" >&2
    exit 2
fi
mkdir -p "$out"/{logs,code,individual20k,scratch_model,finetuned_model,ensemble}
cp "$manifest" "$out/run_manifest.json"
cp "$source"/{exp_scratch_model,exp_finetuned_model}.py "$out/code/"
"$python" - "$out/code/exp_scratch_model.py" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
old = '"provenance": d["provenance"],'
if text.count(old) != 1:
    raise SystemExit("Cannot apply checkpoint provenance fix to this source snapshot")
path.write_text(text.replace(old, '"provenance": provenance,'))
PY
sha256sum "$source"/{exp_scratch_model,exp_finetuned_model,exp_ensemble,gen_individual_predictions}.py \
    "$out"/code/*.py > "$out/logs/code_sha256.txt"
"$python" -m py_compile "$out"/code/*.py
printf '%s\n' 'optimizer=AdamW' 'batch_size=32' 'accumulation=1' 'learning_rate=0.0001' \
    'weight_decay=0.01 (AdamW default)' 'response_variant=main/all_nc20' > "$out/logs/training_protocol.txt"

if [[ -n "$wait_dir" ]]; then
    echo "Waiting for NSD workers before using GPUs 0 and 1"
    for gpu in 0 1; do
        pid=$(cat "$wait_dir/logs/gpu${gpu}.pid")
        while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid" | cut -c1)" != Z ]]; do
            sleep 30
        done
    done
fi
echo "GPU preflight"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
min_free_mib="${LAION_MIN_FREE_MIB:-22000}"
while ! nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
    awk -v min="$min_free_mib" '$1 >= min { usable++ } END { exit !(NR == 2 && usable == 2) }'; do
    echo "Waiting for at least $min_free_mib MiB free on both training GPUs"
    sleep 60
done

subjects=(sub-01 sub-03 sub-05 sub-06 sub-07)
rois=(V1v FFA1 EBA PPA)
run_shard() {
    local family=$1 gpu=$2 index=0 subject roi trainer sizes dest result
    local -a extra
    case "$family" in
        individual)
            trainer=exp_scratch_model; sizes=full; dest=individual20k
            extra=(--save_ckpt)
            ;;
        scratch)
            trainer=exp_scratch_model; sizes=10,50,100,200,300,400,500,600,700,800; dest=scratch_model
            extra=()
            ;;
        finetuned)
            trainer=exp_finetuned_model; sizes=10,50,100,200,300,400,500,600,700,800; dest=finetuned_model
            extra=(--readout_source "$out/individual20k")
            ;;
    esac
    for subject in "${subjects[@]}"; do
        for roi in "${rois[@]}"; do
            if (( index++ % 2 != gpu )); then
                continue
            fi
            echo "$(date -Is) $family $subject $roi GPU $gpu"
            cmd=("$python" -u "$out/code/$trainer.py" --optimizer adamw --accum 1
                --subject "$subject" --roi "$roi" --init imagenet --train_sizes "$sizes"
                --gpu "$gpu" --response_dir "$responses" --out_dir "$out/$dest" "${extra[@]}")
            printf '%q ' "${cmd[@]}" >> "$out/logs/$family.gpu$gpu.commands"
            printf '\n' >> "$out/logs/$family.gpu$gpu.commands"
            "${cmd[@]}" > "$out/logs/${family}_${subject}_${roi}.log" 2>&1 || return 1
            result=imagenet
            if [[ "$family" == finetuned ]]; then result=finetuned; fi
            if [[ ! -s "$out/$dest/res_${subject}_${roi}_${result}.csv" ]]; then
                echo "Expected CSV missing: $family $subject $roi" >&2
                return 1
            fi
        done
    done
}
for family in individual scratch finetuned; do
    run_shard "$family" 0 & worker0=$!
    run_shard "$family" 1 & worker1=$!
    status=0
    wait "$worker0" || status=1
    wait "$worker1" || status=1
    if (( status )); then
        echo "Training failed in $family; see $out/logs" >&2
        exit 1
    fi
done

"$python" -u "$source/gen_individual_predictions.py" \
    --ckpt_dir "$out/individual20k" --out_dir "$out/individual20k/preds" --gpu 0 \
    --analysis-units "$units" --run-manifest "$manifest" > "$out/logs/predictions.log" 2>&1
"$python" -u "$source/exp_ensemble.py" \
    --pred_dir "$out/individual20k/preds" --out_dir "$out/ensemble" --response_dir "$responses" \
    --analysis-units "$units" --run-manifest "$manifest" --n_repeats 100 > "$out/logs/ensemble.log" 2>&1
date -Is > "$out/logs/COMPLETE"
