set -euo pipefail
out="$1"
py="$HOME/pytorch/bin/python"
for subject in {1..8}; do
 "$py" -u code/mycode/experiments/run_nsd_ensemble_raw.py --subject "$subject" --gpu 1 --checkpoint-root "$out/checkpoints" --output-root "$out/ensemble"
done
"$py" -u code/mycode/experiments/train_nsd_small_data_paper.py --subjects 1 2 3 4 5 6 7 8 --methods finetuned --gpu 1 --save-predictions --individual-checkpoint-root "$out/checkpoints" --output-root "$out/small_data"
data="$PWD/data/laion_voxelz_v1/main"
"$py" -u code/mycode/experiments/nsd_to_laion_ensemble_v1.py --gpu 1 --checkpoint-root "$out/checkpoints" --response-dir "$data/all_nc20/main/roi_responses" --analysis-units "$data/analysis_units" --output-dir "$out/nsd_to_laion_transfer"
date -Is > "$out/logs/DOWNSTREAM_COMPLETE"
