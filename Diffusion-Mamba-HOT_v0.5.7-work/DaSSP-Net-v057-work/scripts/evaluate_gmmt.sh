#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
log_dir="$project_dir/output/train_pipeline"
mkdir -p "$log_dir/metrics" "$log_dir/predictions"

for config in deep_all_baseline deep_all_gmmt deep_all_gmmt_rgb_only; do
    checkpoint="$project_dir/output/checkpoints/train/vipt/$config/all_ViPTrack_ep0020.pth.tar"
    until test -s "$checkpoint"; do
        echo "$(date -Is) Waiting for $checkpoint"
        sleep 30
    done
    for domain in VIS NIR RedNIR; do
        echo "$(date -Is) Evaluating $config on $domain"
        "$python_bin" -u tracking/test_hsi_mgpus_all.py \
            --yaml_name "$config" --dataset_name HOT23VAL \
            --data_path "$project_dir/data/HOT2023/validation/HSI-$domain" \
            --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
            --result_dir "$log_dir/predictions/$config/$domain" \
            --metrics_file "$log_dir/metrics/$config-$domain.json" --seed 0 \
            > "$log_dir/eval-$config-$domain.stdout.log" 2>&1
    done
done

"$python_bin" scripts/summarize_gmmt_results.py "$log_dir/metrics" \
    "$log_dir/metrics/summary.json"
echo "$(date -Is) Evaluation completed: $log_dir/metrics/summary.json"
