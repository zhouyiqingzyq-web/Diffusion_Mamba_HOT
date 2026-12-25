#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"

output_dir="$project_dir/output_spatiotemporal_tmoe_clip4"
log_dir="$output_dir/train_pipeline"
log_file="$log_dir/deep_all_spatiotemporal_tmoe_clip4_in32.stdout.log"
pid_file="$log_dir/train.pid"
mkdir -p "$log_dir"
if [[ -e "$log_file" || -e "$pid_file" ]]; then
    echo "Training output already exists: $log_dir" >&2
    exit 1
fi

printf '%s\n' "$$" > "$pid_file"
echo "Training PID $$; log: $log_file"
exec env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt \
    --config deep_all_spatiotemporal_tmoe_clip4_in32 \
    --save_dir "$output_dir" > "$log_file" 2>&1
