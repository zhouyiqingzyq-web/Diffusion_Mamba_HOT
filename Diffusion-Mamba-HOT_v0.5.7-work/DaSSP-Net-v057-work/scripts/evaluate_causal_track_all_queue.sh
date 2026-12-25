#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ || "$1" == 0 ]]; then
    echo "Usage: $0 GPU_INDEX_NONZERO" >&2
    exit 2
fi

gpu="$1"
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=deep_all_spatiotemporal_tmoe_causal_track_all_eff32_in16_acc2
checkpoint_dir="$project_dir/output_causal_track_all_eff32_in16_acc2/checkpoints/train/vipt/$config"
run_dir="$project_dir/output_causal_track_all_eff32_in16_acc2/epoch_eval_imec16/seed0"
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p "$run_dir"
exec >> "$run_dir/status_all_epochs_gpu${gpu}.log" 2>&1
exec 9> "$run_dir/queue.lock"
if ! flock -n 9; then
    echo "$(date -Is) Another all-epoch evaluation queue is running" >&2
    exit 1
fi

echo "$(date -Is) Started epochs 1-20 on physical GPU $gpu"
for epoch in $(seq 1 20); do
    printf -v label 'ep%04d' "$epoch"
    epoch_dir="$run_dir/$label"
    checkpoint="$checkpoint_dir/all_ViPTrack_${label}.pth.tar"
    if [[ -e "$epoch_dir/.complete" ]]; then
        "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
            --root "$project_dir/output_causal_track_all_eff32_in16_acc2/epoch_eval_imec16" \
            --data-dir "$data_dir" --seed 0 --config "$config" \
            --require-epoch "$epoch" --validate-only
        echo "$(date -Is) Skipped validated $label"
        continue
    fi
    while [[ ! -s "$checkpoint" ]]; do
        echo "$(date -Is) Waiting for checkpoint $label"
        sleep 60
    done
    if [[ -e "$epoch_dir/metrics.json" ]]; then
        "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
            --root "$project_dir/output_causal_track_all_eff32_in16_acc2/epoch_eval_imec16" \
            --data-dir "$data_dir" --seed 0 --config "$config" \
            --require-epoch "$epoch" --validate-only
        touch "$epoch_dir/.complete"
        echo "$(date -Is) Recovered validated $label"
    else
        echo "$(date -Is) Evaluating $label on GPU $gpu"
        bash scripts/evaluate_causal_track_all_epoch.sh "$epoch" "$gpu"
        echo "$(date -Is) Completed $label"
    fi
done

flock -x "$run_dir/summary.lock" "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
    --root "$project_dir/output_causal_track_all_eff32_in16_acc2/epoch_eval_imec16" \
    --data-dir "$data_dir" --seed 0 --config "$config"
echo "$(date -Is) Completed all epochs 1-20"
