#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=layerwise_hot2023_qwen_causal_v5_20ep
output_dir="$project_dir/output/output_$config"
log_dir="$output_dir/train_pipeline"
checkpoint="$project_dir/output/output_layerwise_hot2023_qwen_ordered_ep10_resume30_v4/checkpoints/train/vipt/layerwise_hot2023_qwen_ordered_ep10_resume30_v4/all_ViPTrack_ep0030.pth.tar"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p "$log_dir"
exec 9>"$log_dir/train.lock"
flock -n 9 || { echo 'Causal Qwen training is already running' >&2; exit 1; }
test -s "$checkpoint"
test ! -e "$log_dir/train.started" || { echo 'Causal Qwen training was already started' >&2; exit 1; }
printf '%s\n' "$$" > "$log_dir/controller.pid"
touch "$log_dir/train.started"
"$python_bin" -m lib.train.parameter_manifest --config "$config" \
  > "$log_dir/train.stdout.log" 2>&1
# Tracker: visible cuda:0 = physical GPU 1. Frozen Qwen: visible cuda:1 = GPU 0.
exec env CUDA_VISIBLE_DEVICES=1,0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
  --seed 0 --save_dir "$output_dir" >> "$log_dir/train.stdout.log" 2>&1
