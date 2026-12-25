#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=deep_all_spatiotemporal_tmoe_clip4_in32
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
checkpoint_dir="$project_dir/output_spatiotemporal_tmoe_clip4/checkpoints/train/vipt/$config"
root="$project_dir/output_spatiotemporal_tmoe_clip4/epoch_eval_imec16"
run_dir="$root/seed0"
mkdir -p "$run_dir/logs"

# The existing GPU 3 worker evaluates from epoch 1 upwards. This worker
# handles only the distant tail, leaving ample time before the workers meet.
for epoch in 17 18 19 20; do
    printf -v label 'ep%04d' "$epoch"
    checkpoint="$checkpoint_dir/all_ViPTrack_${label}.pth.tar"
    test -s "$checkpoint" || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
    epoch_dir="$run_dir/$label"
    metric="$epoch_dir/metrics.json"
    if [[ ! -s "$metric" ]]; then
        mkdir -p "$epoch_dir/predictions"
        echo "$(date -Is) Starting $label on GPU 1 with seed 0"
        CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_dassp_epoch_eval_gpu1 \
            nice -n 15 ionice -c3 "$python_bin" -u tracking/test_hsi_mgpus_all.py \
            --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
            --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
            --head_policy generated --sample_ensemble 1 --seed 0 \
            --result_dir "$epoch_dir/predictions" --metrics_file "$metric" \
            > "$run_dir/logs/$label.stdout.log" 2>&1
    else
        echo "$(date -Is) Found existing metrics for $label; validating"
    fi
    "$python_bin" scripts/summarize_spatiotemporal_epochs.py \
        --root "$root" --data-dir "$data_dir" --seed 0 \
        --require-epoch "$epoch" --validate-only
    echo "$(date -Is) Completed and validated $label"
done
echo "$(date -Is) GPU 1 tail evaluation completed"
