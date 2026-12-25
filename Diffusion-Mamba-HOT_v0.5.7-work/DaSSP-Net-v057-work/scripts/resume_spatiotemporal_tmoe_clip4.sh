#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
output_dir="$project_dir/output_spatiotemporal_tmoe_clip4"
log_dir="$output_dir/train_pipeline"
log_file="$log_dir/deep_all_spatiotemporal_tmoe_clip4_in32.stdout.log"
checkpoint_dir="$output_dir/checkpoints/train/vipt/deep_all_spatiotemporal_tmoe_clip4_in32"
checkpoint="$checkpoint_dir/all_ViPTrack_ep0006.pth.tar"
if [[ ! -s "$checkpoint" ]]; then
    echo "Missing complete epoch 6 checkpoint: $checkpoint" >&2
    exit 1
fi
if [[ -f "$log_dir/train.pid" ]] && kill -0 "$(cat "$log_dir/train.pid")" 2>/dev/null; then
    echo "Training process is already running" >&2
    exit 1
fi

printf '%s\n' "$$" > "$log_dir/train.pid"
printf '\n%s Resuming from latest complete checkpoint (epoch 6).\n' "$(date -Is)" >> "$log_file"
exec env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt \
    --config deep_all_spatiotemporal_tmoe_clip4_in32 \
    --save_dir "$output_dir" >> "$log_file" 2>&1
