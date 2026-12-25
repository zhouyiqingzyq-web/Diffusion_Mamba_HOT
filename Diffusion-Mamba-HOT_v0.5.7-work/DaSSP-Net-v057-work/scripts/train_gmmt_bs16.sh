#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
output_dir="$project_dir/output_bs16"
log_dir="$output_dir/train_pipeline"
mkdir -p "$log_dir/metrics" "$log_dir/predictions"

run_stage() {
    local config="$1"
    echo "$(date -Is) Starting $config, effective batch 16"
    "$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
        --save_dir "$output_dir" >> "$log_dir/$config.stdout.log" 2>&1
    echo "$(date -Is) Finished $config"
}

run_stage deep_all_gmmt_bs16
run_stage deep_all_gmmt_rgb_only_bs16

for domain in VIS NIR RedNIR; do
    cp "$project_dir/output/train_pipeline/metrics/deep_all_baseline-$domain.json" \
       "$log_dir/metrics/deep_all_baseline-$domain.json"
done

for config in deep_all_gmmt_bs16 deep_all_gmmt_rgb_only_bs16; do
    checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0020.pth.tar"
    test -s "$checkpoint" || { echo "Missing checkpoint: $checkpoint"; exit 1; }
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
    "$log_dir/metrics/summary.json" deep_all_gmmt_bs16 deep_all_gmmt_rgb_only_bs16
echo "$(date -Is) Batch 16 evaluation completed"
