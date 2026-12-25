#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
mkdir -p output
queue_lock="$project_dir/output/.spm_query_tmoe_rgb_ep07_init_3t4s_in8_noacc.lock"
exec 9>"$queue_lock"
flock -n 9 || { echo 'Training is already queued'; exit 1; }

echo "$(date -Is) Waiting for an RTX 4090 with at least 23000 MiB free"
while true; do
    available_gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F, -v target="${TRAIN_GPU:-}" '{gsub(/ /, "", $1)}
            $2 + 0 >= 23000 && (target == "" || $1 == target) {print $1; exit}')"
    if [[ -n "$available_gpu" ]]; then
        echo "$(date -Is) Starting formal training on GPU $available_gpu"
        export TRAIN_GPU="$available_gpu"
        exec bash scripts/train_spm_query_tmoe_rgb_ep07_init_3t4s_in8_noacc.sh
    fi
    sleep 60
done
