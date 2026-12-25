#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
cache="$project_dir/cache/qwen_hot2023_token_priors_v2/IMEC16/test/truck/0001.json"
for ((attempt=0; attempt<120; attempt++)); do
    if [[ -s "$cache" ]]; then
        exec bash scripts/evaluate_imec16_qwen_structured_ep9.sh
    fi
    sleep 15
done
echo "IMEC16 Qwen first-frame cache was not ready within 30 minutes: $cache" >&2
exit 1
