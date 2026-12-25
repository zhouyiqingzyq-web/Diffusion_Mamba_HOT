#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=layerwise_hot2023_qwen_offline_scene_v6_20ep
output_dir="$project_dir/output/output_$config"
log_dir="$output_dir/train_pipeline"
checkpoint="$project_dir/output/output_layerwise_hot2023_qwen_ordered_ep10_resume30_v4/checkpoints/train/vipt/layerwise_hot2023_qwen_ordered_ep10_resume30_v4/all_ViPTrack_ep0030.pth.tar"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p "$log_dir"
exec 9>"$log_dir/train.lock"
flock -n 9 || { echo 'Offline Qwen v6 training is already running' >&2; exit 1; }
test -s "$checkpoint"
test ! -e "$log_dir/train.started" || {
  echo 'Offline Qwen v6 training was already started' >&2; exit 1;
}
printf '%s\n' "$$" > "$log_dir/controller.pid"
trap 'rm -f "$log_dir/controller.pid"' EXIT
"$python_bin" scripts/verify_hot2023_qwen_offline_cache.py --split training \
  > "$log_dir/cache_preflight.stdout.log" 2>&1
"$python_bin" scripts/verify_hot2023_qwen_offline_cache.py --split validation \
  >> "$log_dir/cache_preflight.stdout.log" 2>&1
"$python_bin" -m lib.train.parameter_manifest --config "$config" \
  > "$log_dir/train.stdout.log" 2>&1
touch "$log_dir/train.started"
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 "$python_bin" -u lib/train/run_training.py \
  --script vipt --config "$config" --seed 0 --save_dir "$output_dir" \
  >> "$log_dir/train.stdout.log" 2>&1
