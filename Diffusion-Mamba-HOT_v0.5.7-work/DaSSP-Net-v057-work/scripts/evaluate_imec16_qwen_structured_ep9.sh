#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python_bin=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python
config=layerwise_hot2023_qwen_structured_ep8_v3
data_dir=/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test
checkpoint="$project_dir/output/output_$config/checkpoints/train/vipt/$config/all_ViPTrack_ep0009.pth.tar"
result_dir="$project_dir/output/output_$config/imec16_test_ep0009"
test -s "$checkpoint"
mkdir -p "$result_dir/predictions"

"$python_bin" - <<'PY'
from pathlib import Path
from lib.models.vipt.semantic_cache import load_token_priors

root = Path('/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/cache/qwen_hot2023_token_priors_v2')
data = Path('/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC16Dataset/test')
sources = [sorted((seq / 'HSI-FalseColor').glob('*.jpg'))[0]
           for seq in sorted(data.iterdir()) if seq.is_dir()]
if len(sources) != 35:
    raise ValueError(f'Expected 35 IMEC16 first frames, got {len(sources)}')
load_token_priors(root, sources, 2048, 'cpu')
print('Verified 35 IMEC16 first-frame Qwen token caches', flush=True)
PY

exec env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$python_bin" -u tracking/test_hsi_mgpus_all.py \
    --yaml_name "$config" --dataset_name IMEC16 --data_path "$data_dir" \
    --model_path "$checkpoint" --epoch 9 --mode sequential --threads 1 \
    --num_gpus 1 --result_dir "$result_dir/predictions" \
    --metrics_file "$result_dir/metrics.json" --seed 0
