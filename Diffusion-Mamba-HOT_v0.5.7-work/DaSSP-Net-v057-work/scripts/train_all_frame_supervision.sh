#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ( "$1" != "track_all" && "$1" != "all_losses" ) || ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 {track_all|all_losses} GPU_INDEX" >&2
    exit 2
fi

stage="$1"
gpu="$2"
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"

case "$stage" in
    track_all)
        config=deep_all_spatiotemporal_tmoe_causal_track_all_in4_acc8
        ;;
    all_losses)
        config=deep_all_spatiotemporal_tmoe_causal_all_losses_in4_acc8
        ;;
esac

free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
min_free_mib="${MIN_FREE_MIB:-20000}"
if [[ ! "$free_mib" =~ ^[0-9]+$ || ! "$min_free_mib" =~ ^[0-9]+$ ]]; then
    echo "Could not determine GPU free memory or MIN_FREE_MIB is invalid" >&2
    exit 1
fi
if (( free_mib < min_free_mib )); then
    echo "GPU $gpu has ${free_mib} MiB free; this run requires at least ${min_free_mib} MiB before startup" >&2
    exit 1
fi

output_dir="$project_dir/output_causal_${stage}_in4_acc8"
log_dir="$output_dir/train_pipeline"
log_file="$log_dir/$config.stdout.log"
if [[ -e "$log_file" ]]; then
    echo "Existing log found: $log_file; inspect the run before resuming" >&2
    exit 1
fi
mkdir -p "$log_dir"
echo "Starting $stage on GPU $gpu; log: $log_file"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/mpl_dassp_all_frames \
    /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -u \
    lib/train/run_training.py --script vipt --config "$config" \
    --seed 0 --save_dir "$output_dir" > "$log_file" 2>&1
