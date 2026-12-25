#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=deep_all_gmmt_target_reference_rgb_input_in32
output_dir="$project_dir/output_target_reference_rgb_input_in32"
checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0003.pth.tar"
log_dir="$output_dir/train_pipeline"
mkdir -p "$log_dir" "$output_dir/diagnostics"

echo "$(date -Is) Training RGB-input-only condition control"
"$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
    --save_dir "$output_dir" >> "$log_dir/$config.stdout.log" 2>&1
test -s "$checkpoint"

echo "$(date -Is) Diagnosing RGB-input-only condition control"
"$python_bin" -u scripts/diagnose_gmmt.py --config "$config" \
    --checkpoint "$checkpoint" --sequences-per-domain 4 --sample-steps 1 \
    --output "$output_dir/diagnostics/crop_diagnostic.json" \
    > "$log_dir/crop_diagnostic.stdout.log" 2>&1
if "$python_bin" scripts/check_gmmt_crop_gate.py \
    "$output_dir/diagnostics/crop_diagnostic.json" \
    "$output_dir/diagnostics/crop_gate.json" > "$log_dir/crop_gate.stdout.log" 2>&1; then
    echo "$(date -Is) RGB-input-only crop gate passed"
else
    echo "$(date -Is) RGB-input-only crop gate failed; inspect diagnostics before online evaluation"
fi
