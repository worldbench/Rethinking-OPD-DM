#!/usr/bin/env bash
# Generate images for one benchmark split, index, and validate completeness.
# Usage:
#   bash scripts/eval_checkpoint.sh \
#     configs/teachers/sd35/i2i-global.yaml \
#     "$RETHINK_MODEL_ROOT/students/B1-TI-Dance/final" \
#     I2I_GLOBAL ti-dance 40 4.5
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: bash scripts/eval_checkpoint.sh <interface_config> <checkpoint_dir> <SPLIT> <system_id> [steps=40] [guidance=4.5]" >&2
  exit 1
fi

CONFIG="$1"
CKPT="$2"
SPLIT="$3"
SYSTEM_ID="$4"
STEPS="${5:-40}"
GUIDANCE="${6:-4.5}"

BENCH_ROOT="${RETHINK_BENCH_ROOT:-$PWD/resources/bench}"
OUT_DIR="${RETHINK_OUTPUT_ROOT:-$PWD/runs}/bench/${SYSTEM_ID}/${SPLIT}"
MANIFEST="${BENCH_ROOT}/${SPLIT}/manifest.jsonl"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Prepared benchmark manifest not found: ${MANIFEST}" >&2
  echo "Run: rethink-eval prepare-hf --output-root ${BENCH_ROOT}" >&2
  exit 1
fi

rethink-teacher generate \
  --config "${CONFIG}" \
  --checkpoint "${CKPT}" \
  --allow-cross-route-checkpoint \
  --steps "${STEPS}" \
  --guidance "${GUIDANCE}" \
  --manifest "${MANIFEST}" \
  --output-dir "${OUT_DIR}" \
  --system-id "${SYSTEM_ID}"

rethink-eval index \
  --manifest "${MANIFEST}" \
  --input "${OUT_DIR}/image_map.jsonl" \
  --output "${OUT_DIR}/generations.jsonl"

rethink-eval validate \
  --manifest "${MANIFEST}" \
  --generations "${OUT_DIR}/generations.jsonl" \
  --systems "${SYSTEM_ID}" \
  --verify-images

echo "[RethinkOPD] Validated generations at ${OUT_DIR}/generations.jsonl"
echo "  For T2I routes (Q-Judger): rethink-eval export-qjudger --manifest ${MANIFEST} --generations ${OUT_DIR}/generations.jsonl --output ${OUT_DIR}/qjudger-input.jsonl"
echo "  For I2I/MI2I routes (GPT): rethink-eval judge --manifest ${MANIFEST} --generations ${OUT_DIR}/generations.jsonl --output ${OUT_DIR}/scores.jsonl --backend gpt --model <JUDGE_MODEL>"
