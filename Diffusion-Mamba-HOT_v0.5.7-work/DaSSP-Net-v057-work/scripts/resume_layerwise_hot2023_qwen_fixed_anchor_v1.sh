#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=layerwise_hot2023_qwen_fixed_anchor_v1
output_dir="$project_dir/output/output_$config"
checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0010.pth.tar"
log_dir="$output_dir/train_pipeline"
test -s "$checkpoint"
mkdir -p "$log_dir"
printf '%s\n' "$$" > "$log_dir/resume.pid"
exec env CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-1}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" >> "$log_dir/train.stdout.log" 2>&1
