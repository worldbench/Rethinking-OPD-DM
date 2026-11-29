#!/usr/bin/env bash
# Download released RethinkOPD checkpoints, base models, 33K training data, and 13-route benchmark.
# Usage:
#   bash scripts/download_resources.sh all
#   bash scripts/download_resources.sh models
#   bash scripts/download_resources.sh prefixopd-minimal   # Only checkpoints needed for Table 3 PrefixOPD
#   bash scripts/download_resources.sh bases
#   bash scripts/download_resources.sh train-data
#   bash scripts/download_resources.sh bench
set -euo pipefail

TARGET="${1:-all}"
ROOT_DIR="${RETHINK_RESOURCE_ROOT:-$PWD/resources}"

if [[ -n "${HF_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

download_models_all() {
  echo "[RethinkOPD] Downloading all 78 checkpoint bundles from WeiChow/Rethink-Model -> ${ROOT_DIR}/models"
  rethink-resources models --output "${ROOT_DIR}/models"
}

download_models_prefixopd_minimal() {
  echo "[RethinkOPD] Downloading minimal checkpoints for SD3.5-M TI PrefixOPD (Table 3) -> ${ROOT_DIR}/models"
  rethink-resources models --output "${ROOT_DIR}/models" \
    --model teacher/rl/sd35/t2i-general \
    --model teacher/rl/sd35/i2i-global \
    --model reward/sd35/joint/ur2b/edit-r2
}

download_bases() {
  echo "[RethinkOPD] Downloading pinned SD3.5-Medium & Z-Image base models -> ${ROOT_DIR}/bases"
  rethink-resources bases --output "${ROOT_DIR}/bases"
}

download_train_data() {
  echo "[RethinkOPD] Preparing 33K training data descriptors from WeiChow/Rethink-Train -> ${ROOT_DIR}/train"
  echo "             (Note: requires HF authentication if WeiChow/Rethink-Train is private: hf auth login or export HF_TOKEN=...)"
  rethink-resources train-data --output "${ROOT_DIR}/train"
}

download_bench() {
  echo "[RethinkOPD] Preparing 13-route benchmark from WeiChow/Rethink-Bench -> ${ROOT_DIR}/bench"
  echo "             (Note: requires HF authentication if WeiChow/Rethink-Bench is private: hf auth login or export HF_TOKEN=...)"
  rethink-eval prepare-hf --output-root "${ROOT_DIR}/bench"
}

case "${TARGET}" in
  all)
    download_models_all
    download_bases
    download_train_data
    download_bench
    ;;
  models)
    download_models_all
    ;;
  prefixopd-minimal)
    download_models_prefixopd_minimal
    ;;
  bases)
    download_bases
    ;;
  train-data)
    download_train_data
    ;;
  bench)
    download_bench
    ;;
  *)
    echo "Unknown target '${TARGET}'. Choose from: all | models | prefixopd-minimal | bases | train-data | bench" >&2
    exit 1
    ;;
esac

echo "[RethinkOPD] Done. Export paths before training:"
echo "  export RETHINK_MODEL_ROOT=\"${ROOT_DIR}/models\""
echo "  export RETHINK_DATA_ROOT=\"${ROOT_DIR}/train\""
echo "  export RETHINK_OUTPUT_ROOT=\"\$PWD/runs\""
echo "  export SD35_BASE=\"${ROOT_DIR}/bases/sd35\""
echo "  export ZIMAGE_BASE=\"${ROOT_DIR}/bases/zimage\""
