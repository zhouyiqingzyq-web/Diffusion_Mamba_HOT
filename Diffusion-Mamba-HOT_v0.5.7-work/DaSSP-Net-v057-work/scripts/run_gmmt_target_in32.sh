#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
reference_config=deep_all_gmmt_target_reference_in32
residual_config=deep_all_gmmt_target_residual_in32
reference_output="$project_dir/output_target_reference_in32"
residual_output="$project_dir/output_target_residual_in32"

run_stage() {
    local config="$1"
    local output_dir="$2"
    local epoch="$3"
    local checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep$(printf '%04d' "$epoch").pth.tar"
    local log_dir="$output_dir/train_pipeline"
    mkdir -p "$log_dir/metrics" "$log_dir/predictions" "$output_dir/diagnostics"
    echo "$(date -Is) Training $config"
    echo "$(date -Is) Starting or resuming $config" >> "$log_dir/$config.stdout.log"
    if ! "$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
        --save_dir "$output_dir" >> "$log_dir/$config.stdout.log" 2>&1; then
        echo "Training failed for $config; see $log_dir/$config.stdout.log"
        return 1
    fi
    test -s "$checkpoint" || { echo "Missing checkpoint: $checkpoint"; exit 1; }
    echo "$(date -Is) Diagnosing $config"
    if ! "$python_bin" -u scripts/diagnose_gmmt.py --config "$config" \
        --checkpoint "$checkpoint" --sequences-per-domain 4 --sample-steps 1 \
        --output "$output_dir/diagnostics/crop_diagnostic.json" \
        > "$log_dir/crop_diagnostic.stdout.log" 2>&1; then
        echo "Crop diagnosis failed for $config; see $log_dir/crop_diagnostic.stdout.log"
        return 1
    fi
    if ! "$python_bin" scripts/check_gmmt_crop_gate.py \
        "$output_dir/diagnostics/crop_diagnostic.json" \
        "$output_dir/diagnostics/crop_gate.json" > "$log_dir/crop_gate.stdout.log" 2>&1; then
        echo "$(date -Is) Crop gate failed for $config; stopping pipeline"
        return 2
    fi
    echo "$(date -Is) Crop gate passed for $config"
}

run_stage "$reference_config" "$reference_output" 5
run_stage "$residual_config" "$residual_output" 5

checkpoint="$residual_output/checkpoints/train/vipt/$residual_config/all_ViPTrack_ep0005.pth.tar"
log_dir="$residual_output/train_pipeline"
echo "$(date -Is) Both crop gates passed; running complete HOT2023 validation"
for domain in VIS NIR RedNIR; do
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
        --yaml_name "$residual_config" --dataset_name HOT23VAL \
        --data_path "$project_dir/data/HOT2023/validation/HSI-$domain" \
        --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
        --result_dir "$log_dir/predictions/$residual_config/$domain" \
        --metrics_file "$log_dir/metrics/$residual_config-$domain.json" --seed 0 \
        > "$log_dir/eval-$residual_config-$domain.stdout.log" 2>&1
done
echo "$(date -Is) Complete HOT2023 validation finished"
