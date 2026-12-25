#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config="deep_all_layerwise_spectral_query_imec25_ft_hot_ep40_20ep_in4"
output_dir="$project_dir/output/output_layerwise_spectral_query_imec25_ft_hot_ep40_20ep_in4"
log_dir="$output_dir/train_pipeline"
log_file="$log_dir/$config.stdout.log"
train_gpu="${TRAIN_GPU:-1}"

if [[ -e "$output_dir" ]]; then
    echo "Training output already exists: $output_dir" >&2
    exit 1
fi
mkdir -p "$log_dir"
checkpoint_store="/var/tmp/zhouyiqing/hyperdasspsmp/output_layerwise_spectral_query_imec25_ft_hot_ep40_20ep_in4_checkpoints"
mkdir -p "$checkpoint_store"
ln -s "$checkpoint_store" "$output_dir/checkpoints"
printf '%s\n' "$$" > "$log_dir/train.pid"

/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    -m lib.train.parameter_manifest --config "$config" > "$log_file" 2>&1

exec env CUDA_VISIBLE_DEVICES="$train_gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" >> "$log_file" 2>&1
