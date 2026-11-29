#!/usr/bin/env bash
# Launch PrefixOPD training (or --dry-run config validation).
# Usage:
#   bash scripts/train_prefixopd.sh sd35_ti_ur2b           # Primary Table 3 recipe (UnifiedReward-Edit I2I teacher)
#   bash scripts/train_prefixopd.sh sd35_ti_ur2b --dry-run
#   bash scripts/train_prefixopd.sh sd35_ti                # Standard RL-teacher TI recipe
#   bash scripts/train_prefixopd.sh sd35_tim               # 3-teacher TIM consolidation
#   bash scripts/train_prefixopd.sh zimage_ti              # Cross-backbone Z-Image TI
#   bash scripts/train_prefixopd.sh zimage_tim             # Cross-backbone Z-Image TIM
set -euo pipefail

PRESET="${1:-sd35_ti_ur2b}"
shift || true

NUM_GPUS="${NUM_GPUS:-8}"
export RETHINK_MODEL_ROOT="${RETHINK_MODEL_ROOT:-$PWD/resources/models}"
export RETHINK_DATA_ROOT="${RETHINK_DATA_ROOT:-$PWD/resources/train}"
export RETHINK_OUTPUT_ROOT="${RETHINK_OUTPUT_ROOT:-$PWD/runs}"
export SD35_BASE="${SD35_BASE:-$PWD/resources/bases/sd35}"
export ZIMAGE_BASE="${ZIMAGE_BASE:-$PWD/resources/bases/zimage}"

case "${PRESET}" in
  sd35_ti_ur2b) CONFIG="configs/opd/sd35/ti/prefixopd_ur2b.yaml" ;;
  sd35_ti)      CONFIG="configs/opd/sd35/ti/prefixopd.yaml" ;;
  sd35_tim)     CONFIG="configs/opd/sd35/tim/prefixopd.yaml" ;;
  zimage_ti)    CONFIG="configs/opd/zimage/ti/prefixopd.yaml" ;;
  zimage_tim)   CONFIG="configs/opd/zimage/tim/prefixopd.yaml" ;;
  *)
    echo "Unknown preset '${PRESET}'. Choose from: sd35_ti_ur2b | sd35_ti | sd35_tim | zimage_ti | zimage_tim" >&2
    exit 1
    ;;
esac

if [[ "${1:-}" == "--dry-run" ]]; then
  rethink-train --config "${CONFIG}" --dry-run
  exit 0
fi

accelerate launch --num_processes "${NUM_GPUS}" -m src.cli.train --config "${CONFIG}" "$@"
