set -euo pipefail
out="$1"
while ps -p "$2" -o stat= | grep -q '^[^Z]'; do sleep 10; done
for subject in {1..8}; do
 "$HOME/pytorch/bin/python" -u code/mycode/experiments/run_nsd_ensemble_raw.py --subject "$subject" --gpu 1 --checkpoint-root "$out/checkpoints" --output-root "$out/ensemble"
done
date -Is > "$out/logs/ENSEMBLES_COMPLETE"
