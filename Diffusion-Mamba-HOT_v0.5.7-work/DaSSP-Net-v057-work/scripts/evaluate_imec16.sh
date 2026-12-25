#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
output_dir="$project_dir/output_imec16"
mkdir -p "$output_dir/metrics" "$output_dir/predictions" "$output_dir/logs"

configs=(deep_all_baseline deep_all_gmmt_target_reference_late_in32 deep_all_gmmt_target_residual_track_in32)
checkpoints=(
  output/checkpoints/train/vipt/deep_all_baseline/all_ViPTrack_ep0020.pth.tar
  output_target_reference_late_in32/checkpoints/train/vipt/deep_all_gmmt_target_reference_late_in32/all_ViPTrack_ep0003.pth.tar
  output_target_residual_track_in32/checkpoints/train/vipt/deep_all_gmmt_target_residual_track_in32/all_ViPTrack_ep0003.pth.tar
)
gpus=(0 1 2)
pids=()

for index in "${!configs[@]}"; do
  config="${configs[$index]}"
  checkpoint="${checkpoints[$index]}"
  test -s "$checkpoint"
  echo "$(date -Is) Starting $config on GPU ${gpus[$index]}"
  CUDA_VISIBLE_DEVICES="${gpus[$index]}" MPLCONFIGDIR=/tmp/mpl_imec16 \
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
      --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
      --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
      --result_dir "$output_dir/predictions/$config" \
      --metrics_file "$output_dir/metrics/$config.json" --seed 0 \
      > "$output_dir/logs/$config.stdout.log" 2>&1 &
  pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "$(date -Is) Failed: ${configs[$index]} (see output_imec16/logs)" >&2
    failed=1
  else
    echo "$(date -Is) Completed: ${configs[$index]}"
  fi
done
if (( failed != 0 )); then
  exit 1
fi
MPLCONFIGDIR=/tmp/mpl_imec16 "$python_bin" scripts/summarize_imec16.py
