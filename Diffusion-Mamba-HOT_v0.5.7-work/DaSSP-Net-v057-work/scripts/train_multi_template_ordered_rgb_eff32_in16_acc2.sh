#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/train_multi_template_ordered_rgb_bgr_ep20_init_eff32_in8_acc4.sh" "$@"
