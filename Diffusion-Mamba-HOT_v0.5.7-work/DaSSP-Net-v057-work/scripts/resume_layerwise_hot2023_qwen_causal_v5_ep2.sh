#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=layerwise_hot2023_qwen_causal_v5_20ep
output_dir="$project_dir/output/output_$config"
log_dir="$output_dir/train_pipeline"
checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0002.pth.tar"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p "$log_dir"
exec 9>"$log_dir/train.lock"
flock -n 9 || { echo 'Causal Qwen training is already running' >&2; exit 1; }
test -s "$checkpoint"
if test -f "$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0020.pth.tar"; then
  echo 'Epoch 20 checkpoint already exists' >&2
  exit 1
fi
printf '%s\n' "$$" > "$log_dir/resume.controller.pid"
printf '\n=== Resume v5 from epoch 2 on %s ===\n' "$(date --iso-8601=seconds)" >> "$log_dir/train.stdout.log"
exec env CUDA_VISIBLE_DEVICES=1,0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
  --seed 0 --save_dir "$output_dir" >> "$log_dir/train.stdout.log" 2>&1
