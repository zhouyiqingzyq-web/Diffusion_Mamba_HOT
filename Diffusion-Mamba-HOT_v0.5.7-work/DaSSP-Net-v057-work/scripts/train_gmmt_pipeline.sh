#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
log_dir="$project_dir/output/train_pipeline"
mkdir -p "$log_dir"

run_stage() {
    local config="$1"
    echo "$(date -Is) Starting $config"
    "$python_bin" -u lib/train/run_training.py --script vipt --config "$config" \
        --save_dir "$project_dir/output" > "$log_dir/$config.stdout.log" 2>&1
    echo "$(date -Is) Finished $config"
}

run_stage deep_all_baseline
baseline_file="$project_dir/output/checkpoints/train/vipt/deep_all_baseline/all_ViPTrack_ep0020.pth.tar"
test -s "$baseline_file" || { echo "Missing baseline checkpoint: $baseline_file"; exit 1; }
run_stage deep_all_gmmt
run_stage deep_all_gmmt_rgb_only
