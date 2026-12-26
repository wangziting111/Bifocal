#!/usr/bin/env bash
# End-to-end Bifocal training pipeline for one backbone and random seed.
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_train_pipeline.sh configs/prostt5.yaml runs/prostt5_s42 42
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <output_dir> [seed] [threads]}"
OUT_DIR="${2:?Usage: $0 <config.yaml> <output_dir> [seed] [threads]}"
SEED="${3:-42}"
THREADS="${4:-32}"
PY="${PYTHON:-python3}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

echo "[1/3] Training Global Projection Head..."
"${PY}" -u scripts/train_global.py --config "${CONFIG}" --output-dir "${OUT_DIR}" --seed "${SEED}"

echo "[2/3] Training H1 (Local Geometry Tokenizer)..."
"${PY}" -u scripts/train_head1.py --config "${CONFIG}" --output-dir "${OUT_DIR}" --seed "${SEED}"

echo "[3/3] Training H2 (Correspondence Tokenizer) and Calibrating Substitution Parameters..."
"${PY}" -u scripts/train_head2_and_calibrate.py \
    --config "${CONFIG}" --output-dir "${OUT_DIR}" --seed "${SEED}" --threads "${THREADS}"

echo "[Bifocal] Training pipeline complete -> ${OUT_DIR}"
