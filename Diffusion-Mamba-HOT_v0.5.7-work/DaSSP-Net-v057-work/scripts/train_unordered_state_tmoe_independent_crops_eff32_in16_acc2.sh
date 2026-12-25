#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"

config="deep_all_spatiotemporal_tmoe_unordered_state_all_independent_crops_eff32_in16_acc2"
output_dir="$project_dir/output_unordered_state_tmoe_independent_crops_eff32_in16_acc2"
log_dir="$output_dir/train_pipeline"
log_file="$log_dir/$config.stdout.log"
pid_file="$log_dir/train.pid"

if [[ -e "$output_dir" ]]; then
    echo "Training output already exists: $output_dir" >&2
    exit 1
fi
mkdir -p "$log_dir"
printf '%s\n' "$$" > "$pid_file"
echo "Training PID $$; log: $log_file"

exec env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" > "$log_file" 2>&1
