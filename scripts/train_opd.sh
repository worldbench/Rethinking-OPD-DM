#!/usr/bin/env bash
# Launch any OPD method (prefixopd, danceopd, diffusionopd, flowopd) on any backbone & mixture.
# Usage:
#   bash scripts/train_opd.sh sd35 ti danceopd
#   bash scripts/train_opd.sh zimage tim diffusionopd --dry-run
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/train_opd.sh <sd35|zimage> <ti|tim> <prefixopd|prefixopd_ur2b|danceopd|diffusionopd|flowopd> [--dry-run ...]" >&2
  exit 1
fi

BACKBONE="$1"
MIXTURE="$2"
METHOD="$3"
shift 3

CONFIG="configs/opd/${BACKBONE}/${MIXTURE}/${METHOD}.yaml"
if [[ ! -f "${CONFIG}" ]]; then
  echo "Config not found: ${CONFIG}" >&2
  exit 1
fi

NUM_GPUS="${NUM_GPUS:-8}"
export RETHINK_MODEL_ROOT="${RETHINK_MODEL_ROOT:-$PWD/resources/models}"
export RETHINK_DATA_ROOT="${RETHINK_DATA_ROOT:-$PWD/resources/train}"
export RETHINK_OUTPUT_ROOT="${RETHINK_OUTPUT_ROOT:-$PWD/runs}"
export SD35_BASE="${SD35_BASE:-$PWD/resources/bases/sd35}"
export ZIMAGE_BASE="${ZIMAGE_BASE:-$PWD/resources/bases/zimage}"

if [[ "${1:-}" == "--dry-run" ]]; then
  rethink-train --config "${CONFIG}" --dry-run
  exit 0
fi

accelerate launch --num_processes "${NUM_GPUS}" -m src.cli.train --config "${CONFIG}" "$@"
