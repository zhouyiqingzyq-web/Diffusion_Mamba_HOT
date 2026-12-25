#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 EPOCH GPU_INDEX" >&2
    exit 2
fi

epoch="$1"
gpu="$2"
if (( epoch < 1 || epoch > 20 )); then
    echo "This evaluation accepts epochs 1 through 20" >&2
    exit 2
fi

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=deep_all_spatiotemporal_tmoe_causal_track_all_eff32_in16_acc2
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
checkpoint_dir="$project_dir/output_causal_track_all_eff32_in16_acc2/checkpoints/train/vipt/$config"
root="$project_dir/output_causal_track_all_eff32_in16_acc2/epoch_eval_imec16"
run_dir="$root/seed0"
printf -v label 'ep%04d' "$epoch"
checkpoint="$checkpoint_dir/all_ViPTrack_${label}.pth.tar"
epoch_dir="$run_dir/$label"
metric="$epoch_dir/metrics.json"
log="$run_dir/logs/$label.stdout.log"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python

test -s "$checkpoint"
test -d "$data_dir"
mkdir -p "$epoch_dir/predictions" "$run_dir/logs"
if [[ -e "$metric" || -e "$log" || -e "$epoch_dir/.complete" ]]; then
    echo "Evaluation output already exists for $label; inspect before restarting" >&2
    exit 1
fi

exec >> "$log" 2>&1
echo "$(date -Is) Starting $label on physical GPU $gpu, seed 0"
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MPLCONFIGDIR="/tmp/mpl_dassp_${label}_gpu${gpu}" \
    nice -n 10 "$python_bin" -u tracking/test_hsi_mgpus_all.py \
    --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
    --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
    --head_policy generated --sample_ensemble 1 --seed 0 \
    --result_dir "$epoch_dir/predictions" --metrics_file "$metric"

"$python_bin" scripts/summarize_spatiotemporal_epochs.py \
    --root "$root" --data-dir "$data_dir" --seed 0 --config "$config" \
    --require-epoch "$epoch" --validate-only
touch "$epoch_dir/.complete"
echo "$(date -Is) Completed and validated $label"

flock -x "$run_dir/summary.lock" "$python_bin" \
    scripts/summarize_spatiotemporal_epochs.py \
    --root "$root" --data-dir "$data_dir" --seed 0 --config "$config"
