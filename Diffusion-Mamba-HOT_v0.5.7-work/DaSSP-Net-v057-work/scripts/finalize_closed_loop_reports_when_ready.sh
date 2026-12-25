#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
config=deep_all_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4
output_dir="$project_dir/output_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4"

while ! "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
    --root "$output_dir/epoch_eval_imec16" --data-dir "$data_dir" \
    --seed 0 --config "$config" --require-epoch 1 --validate-only \
    >/dev/null 2>&1; do
    sleep 30
done
"$python_bin" scripts/report_closed_loop_ep0001.py
"$python_bin" scripts/summarize_spatiotemporal_epochs.py \
    --root "$output_dir/epoch_eval_imec16" --data-dir "$data_dir" \
    --seed 0 --config "$config"

ablation="$project_dir/output_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4/memory_ablation_imec16/seed0"
while [[ ! -s "$ablation/first_only_recurrent/ep0020/metrics.json" || \
         ! -s "$ablation/first_only_reset/ep0020/metrics.json" ]]; do
    sleep 30
done
sleep 3
"$python_bin" scripts/report_multi_template_memory_ablation.py
