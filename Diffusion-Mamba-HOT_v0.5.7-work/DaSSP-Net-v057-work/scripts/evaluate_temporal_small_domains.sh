#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python

for variant in first_only history history_state; do
    config="deep_all_temporal_${variant}_in32"
    checkpoint="output_temporal_${variant}_in32/checkpoints/train/vipt/${config}/all_ViPTrack_ep0001.pth.tar"
    output="output_temporal_ablation/${variant}"
    mkdir -p "$output/metrics" "$output/logs"
    for domain in NIR RedNIR; do
        mkdir -p "$output/predictions/$domain"
        "$python_bin" -u tracking/test_hsi_mgpus_all.py \
            --yaml_name "$config" --dataset_name HOT23VAL \
            --data_path "data/HOT2023/validation/HSI-${domain}" \
            --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
            --seed 0 --result_dir "$output/predictions/$domain" \
            --metrics_file "$output/metrics/$domain.json" \
            > "$output/logs/$domain.stdout.log" 2>&1
    done
done
