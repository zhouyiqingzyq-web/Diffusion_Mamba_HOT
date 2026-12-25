#!/usr/bin/env bash
# Prepare all frozen Qwen scene tokens; never starts tracking training or test.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
gpu="${1:-2}"
qwen_python=/data/zhouyiqing/tmp/Qwen-DasspNet/.venv-qwen/bin/python
tracker_python=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p output/offline_qwen_v6
exec 9>output/offline_qwen_v6/cache.lock
flock -n 9 || { echo 'Offline Qwen cache builder is already running' >&2; exit 1; }
printf '%s\n' "$$" > output/offline_qwen_v6/cache.pid
trap 'rm -f output/offline_qwen_v6/cache.pid' EXIT
for split in training validation; do
  CUDA_VISIBLE_DEVICES="$gpu" "$qwen_python" -u \
    scripts/prepare_hot2023_qwen_full_frame_visual.py \
    --split "$split" --device cuda:0
  "$tracker_python" scripts/verify_hot2023_qwen_offline_cache.py \
    --split "$split"
done
printf '%s\n' 'HOT2023 offline Qwen caches complete and verified'
