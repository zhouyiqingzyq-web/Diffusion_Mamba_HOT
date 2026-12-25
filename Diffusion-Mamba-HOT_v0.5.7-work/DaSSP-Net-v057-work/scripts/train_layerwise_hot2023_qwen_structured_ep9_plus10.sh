#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
config=layerwise_hot2023_qwen_structured_ep9_plus10
output_dir="$project_dir/output/output_$config"
log_dir="$output_dir/train_pipeline"
cache="$project_dir/cache/qwen_hot2023_token_priors_v2/training"
mkdir -p "$log_dir"
if [[ -e "$log_dir/train.started" ]]; then
    echo "Experiment already started: $output_dir" >&2
    exit 1
fi
printf '%s\n' "$$" > "$log_dir/controller.pid"
while ! CACHE_DIR="$cache" python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ['CACHE_DIR'])
expected = {'VIS': 54, 'NIR': 40, 'RedNIR': 15}
counts = {d: len(list((root / d).glob('*/*.json'))) for d in expected}
paired = all(p.with_suffix('.tokens.npz').is_file() for p in root.glob('*/*/*.json'))
if counts != expected or not paired:
    raise SystemExit(f'Waiting for HOT2023 Qwen training priors: {counts}, paired={paired}')
PY
do
    sleep 30
done
touch "$log_dir/train.started"
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m lib.train.parameter_manifest \
    --config "$config" > "$log_dir/train.stdout.log" 2>&1
exec env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" >> "$log_dir/train.stdout.log" 2>&1
