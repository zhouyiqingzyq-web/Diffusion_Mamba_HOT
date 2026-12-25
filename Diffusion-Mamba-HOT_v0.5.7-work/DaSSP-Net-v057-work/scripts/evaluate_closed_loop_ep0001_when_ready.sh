#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config="deep_all_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4"
output_dir="$project_dir/output_multi_template_closed_loop_rgb_ep07_init_eff32_in8_acc4"
checkpoint="$output_dir/checkpoints/train/vipt/$config/all_ViPTrack_ep0001.pth.tar"
result_dir="$output_dir/epoch_eval_imec16/seed0/ep0001"
mkdir -p "$result_dir"

# The trainer writes a large checkpoint directly. Wait until its size is stable.
while true; do
    if [[ -s "$checkpoint" ]]; then
        first_size="$(stat -c %s "$checkpoint")"
        sleep 15
        second_size="$(stat -c %s "$checkpoint")"
        if [[ "$first_size" == "$second_size" && "$second_size" -gt 500000000 ]]; then
            break
        fi
    fi
    sleep 30
done

exec env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    tracking/test_hsi_mgpus_all.py --yaml_name "$config" --dataset_name IMEC16 \
    --data_path /data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test \
    --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
    --head_policy generated --sample_ensemble 1 --seed 0 \
    --record_frame_diagnostics --result_dir "$result_dir/predictions" \
    --metrics_file "$result_dir/metrics.json" > "$result_dir/stdout.log" 2>&1
