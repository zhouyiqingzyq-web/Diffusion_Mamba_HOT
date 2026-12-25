#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"

config="deep_all_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4"
output_dir="$project_dir/output_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4"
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

/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    -m lib.train.parameter_manifest --config "$config" > "$log_file" 2>&1

exec env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" >> "$log_file" 2>&1
