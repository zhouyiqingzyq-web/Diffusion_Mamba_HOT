#!/usr/bin/env bash
# Prepare frozen Qwen scene features for the existing IMEC16 test protocol.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
gpu="${1:-1}"
qwen_python=/data/zhouyiqing/tmp/Qwen-DasspNet/.venv-qwen/bin/python
tracker_python=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
mkdir -p output/offline_qwen_v6
exec 9>output/offline_qwen_v6/imec16_cache.lock
flock -n 9 || { echo 'IMEC16 offline Qwen cache builder is already running' >&2; exit 1; }
printf '%s\n' "$$" > output/offline_qwen_v6/imec16_cache.pid
trap 'rm -f output/offline_qwen_v6/imec16_cache.pid' EXIT
CUDA_VISIBLE_DEVICES="$gpu" "$qwen_python" -u \
  scripts/prepare_hot2023_qwen_full_frame_visual.py \
  --dataset imec16 --split test --device cuda:0
"$tracker_python" scripts/verify_hot2023_qwen_offline_cache.py \
  --dataset imec16 --split test
printf '%s\n' 'IMEC16 offline Qwen cache complete and verified'
