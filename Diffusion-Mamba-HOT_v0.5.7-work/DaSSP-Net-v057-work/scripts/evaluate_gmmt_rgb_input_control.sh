#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=deep_all_gmmt_target_reference_rgb_input_in32
output_dir="$project_dir/output_target_reference_rgb_input_in32"
checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0003.pth.tar"
log_dir="$output_dir/train_pipeline"
test -s "$checkpoint"
mkdir -p "$log_dir/metrics" "$log_dir/predictions"

for domain in VIS NIR RedNIR; do
    echo "$(date -Is) Evaluating strict RGB-input condition on $domain"
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
        --yaml_name "$config" --dataset_name HOT23VAL \
        --data_path "$project_dir/data/HOT2023/validation/HSI-$domain" \
        --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
        --result_dir "$log_dir/predictions/$config/$domain" \
        --metrics_file "$log_dir/metrics/$config-$domain.json" --seed 0 \
        > "$log_dir/eval-$config-$domain.stdout.log" 2>&1
done
echo "$(date -Is) RGB-input-only online evaluation finished"
