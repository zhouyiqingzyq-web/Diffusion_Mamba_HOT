#!/usr/bin/env bash
# Complete the four interrupted full-sequence IMEC16 runs from their initial RNG state.
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
output_dir="$project_dir/output_temporal_imec16"

run_one() {
  local seed="$1" variant="$2" gpu="$3"
  local config="deep_all_temporal_${variant}_in32"
  local checkpoint="output_temporal_${variant}_in32/checkpoints/train/vipt/${config}/all_ViPTrack_ep0001.pth.tar"
  local stage="$output_dir/seed${seed}/rerun_${variant}"
  test -s "$checkpoint"
  if test -e "$stage/metrics.json"; then
    echo "Staged metrics already exist: $stage/metrics.json" >&2
    return 1
  fi
  mkdir -p "$stage/predictions"
  echo "$(date -Is) Starting seed=$seed variant=$variant gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_temporal_imec16 \
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
      --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
      --model_path "$checkpoint" --mode sequential --threads 1 --num_gpus 1 \
      --result_dir "$stage/predictions" --metrics_file "$stage/metrics.json" \
      --seed "$seed" > "$stage/stdout.log" 2>&1
  "$python_bin" - "$stage" "$data_dir" "$seed" "$config" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

stage, data_dir = map(Path, sys.argv[1:3])
seed = int(sys.argv[3])
config = sys.argv[4]
metrics = json.loads((stage / 'metrics.json').read_text())
sequences = sorted(p for p in data_dir.iterdir() if p.is_dir())
assert len(sequences) == 35
assert metrics['sequences'] == len(sequences)
assert metrics['seed'] == seed and metrics['config'] == config
assert set(metrics['per_sequence_auc']) == {p.name for p in sequences}
for sequence in sequences:
    predictions = np.loadtxt(stage / 'predictions' / f'vis-{sequence.name}.txt', ndmin=2)
    ground_truth = np.loadtxt(sequence / 'HSI-FalseColor/groundtruth_rect.txt', ndmin=2)
    assert predictions.shape == ground_truth.shape, sequence.name
    assert np.isfinite(predictions).all(), sequence.name
print(f'Validated {len(sequences)} complete sequences, AUC={metrics["auc"]:.6f}')
PY
  local destination="$output_dir/seed${seed}"
  mkdir -p "$destination/predictions/$variant" "$destination/metrics" "$destination/logs"
  cp -f "$stage"/predictions/vis-*.txt "$destination/predictions/$variant/"
  cp -f "$stage/metrics.json" "$destination/metrics/$variant.json"
  cp -f "$stage/stdout.log" "$destination/logs/$variant.stdout.log"
  echo "$(date -Is) Published seed=$seed variant=$variant"
}

pids=()
labels=()
for seed in 1 2; do
  for variant in history history_state; do
    gpu=1
    if [[ "$variant" == history_state ]]; then gpu=2; fi
    run_one "$seed" "$variant" "$gpu" &
    pids+=("$!")
    labels+=("seed${seed}/${variant}")
  done
done

failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "$(date -Is) Failed: ${labels[$index]}" >&2
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then exit "$failed"; fi

"$python_bin" scripts/compare_temporal_imec16.py --seeds 0 1 2 \
  --output "$output_dir/comparison_seeds012.json"
echo "$(date -Is) Completed all three-seed IMEC16 comparisons"
