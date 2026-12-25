#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
gpu="${1:-3}"
seed="${2:-0}"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=deep_all_spatiotemporal_tmoe_clip4_in32
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
checkpoint_dir="$project_dir/output_spatiotemporal_tmoe_clip4/checkpoints/train/vipt/$config"
root="$project_dir/output_spatiotemporal_tmoe_clip4/epoch_eval_imec16"
run_dir="$root/seed${seed}"
mkdir -p "$run_dir/logs"

for epoch in $(seq 1 20); do
    printf -v label 'ep%04d' "$epoch"
    checkpoint="$checkpoint_dir/all_ViPTrack_${label}.pth.tar"
    test -s "$checkpoint" || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
    epoch_dir="$run_dir/$label"
    metric="$epoch_dir/metrics.json"
    if [[ ! -s "$metric" ]]; then
        mkdir -p "$epoch_dir/predictions"
        echo "$(date -Is) Starting $label on GPU $gpu with seed $seed"
        CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_dassp_epoch_eval \
            "$python_bin" -u tracking/test_hsi_mgpus_all.py \
            --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
            --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
            --head_policy generated --sample_ensemble 1 --seed "$seed" \
            --result_dir "$epoch_dir/predictions" --metrics_file "$metric" \
            > "$run_dir/logs/$label.stdout.log" 2>&1
    else
        echo "$(date -Is) Found existing metrics for $label; validating"
    fi
    "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
        --root "$root" --data-dir "$data_dir" --seed "$seed" \
        --require-epoch "$epoch"
    echo "$(date -Is) Completed and validated $label"
done
echo "$(date -Is) All 20 epochs evaluated"
