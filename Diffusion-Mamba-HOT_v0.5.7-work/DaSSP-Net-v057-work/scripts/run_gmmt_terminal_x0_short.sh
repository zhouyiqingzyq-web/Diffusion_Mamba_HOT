#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=deep_all_gmmt_terminal_x0_short
output_dir="$project_dir/output_terminal_x0_short"
log_dir="$output_dir/train_pipeline"
mkdir -p "$log_dir/metrics" "$log_dir/predictions" "$output_dir/diagnostics"

echo "$(date -Is) Starting terminal-x0 short training"
"$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
    --save_dir "$output_dir" >> "$log_dir/$config.stdout.log" 2>&1

checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0003.pth.tar"
test -s "$checkpoint" || { echo "Missing checkpoint: $checkpoint"; exit 1; }
echo "$(date -Is) Running held-out crop diagnosis"
"$python_bin" -u scripts/diagnose_gmmt.py --config "$config" \
    --checkpoint "$checkpoint" --sequences-per-domain 4 --sample-steps 1 \
    --output "$output_dir/diagnostics/crop_diagnostic.json" \
    > "$log_dir/crop_diagnostic.stdout.log" 2>&1

if ! "$python_bin" scripts/check_gmmt_crop_gate.py \
    "$output_dir/diagnostics/crop_diagnostic.json" \
    "$output_dir/diagnostics/crop_gate.json" > "$log_dir/crop_gate.stdout.log" 2>&1; then
    echo "$(date -Is) Crop gate failed; full online evaluation was not started"
    exit 2
fi

echo "$(date -Is) Crop gate passed; starting full HOT2023 validation"
for domain in VIS NIR RedNIR; do
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
        --yaml_name "$config" --dataset_name HOT23VAL \
        --data_path "$project_dir/data/HOT2023/validation/HSI-$domain" \
        --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
        --result_dir "$log_dir/predictions/$config/$domain" \
        --metrics_file "$log_dir/metrics/$config-$domain.json" --seed 0 \
        > "$log_dir/eval-$config-$domain.stdout.log" 2>&1
done
echo "$(date -Is) Full HOT2023 validation completed"
