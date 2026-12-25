#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
seed="${1:-0}"
output_dir="$project_dir/output_temporal_imec16/seed${seed}"
mkdir -p "$output_dir/metrics" "$output_dir/logs"

variants=(first_only history history_state)
gpus=(0 1 2)
pids=()
for index in "${!variants[@]}"; do
  variant="${variants[$index]}"
  config="deep_all_temporal_${variant}_in32"
  checkpoint="output_temporal_${variant}_in32/checkpoints/train/vipt/${config}/all_ViPTrack_ep0001.pth.tar"
  test -s "$checkpoint"
  echo "$(date -Is) Starting $variant seed $seed on GPU ${gpus[$index]}"
  CUDA_VISIBLE_DEVICES="${gpus[$index]}" MPLCONFIGDIR=/tmp/mpl_temporal_imec16 \
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
      --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
      --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
      --result_dir "$output_dir/predictions/$variant" \
      --metrics_file "$output_dir/metrics/$variant.json" --seed "$seed" \
      > "$output_dir/logs/$variant.stdout.log" 2>&1 &
  pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "$(date -Is) Failed: ${variants[$index]}" >&2
    failed=1
  else
    echo "$(date -Is) Completed: ${variants[$index]}"
  fi
done
exit "$failed"
