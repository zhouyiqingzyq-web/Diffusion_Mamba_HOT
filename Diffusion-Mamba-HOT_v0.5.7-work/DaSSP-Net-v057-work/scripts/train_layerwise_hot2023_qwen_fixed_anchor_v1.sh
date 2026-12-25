#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config="layerwise_hot2023_qwen_fixed_anchor_v1"
output_dir="$project_dir/output/output_$config"
log_dir="$output_dir/train_pipeline"
train_gpu="${TRAIN_GPU:-1}"
if [[ -e "$output_dir" ]]; then
    echo "Training output already exists: $output_dir" >&2
    exit 1
fi
python - <<'PY'
from pathlib import Path
p=Path('cache/qwen_hot2023_first_v1/training')
counts={domain:len(list((p/domain).glob('*/*.json'))) for domain in ('VIS','NIR','RedNIR')}
if counts!={'VIS':54,'NIR':40,'RedNIR':15}:
    raise SystemExit(f'First-frame Qwen training cache incomplete: {counts}')
PY
mkdir -p "$log_dir"
printf '%s\n' "$$" > "$log_dir/train.pid"
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m lib.train.parameter_manifest \
    --config "$config" > "$log_dir/train.stdout.log" 2>&1
exec env CUDA_VISIBLE_DEVICES="$train_gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" >> "$log_dir/train.stdout.log" 2>&1
