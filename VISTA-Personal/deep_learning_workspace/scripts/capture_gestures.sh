#!/usr/bin/env bash

set -euo pipefail

DATA_CONFIG="${1:-gesture_dataset.template.yaml}"
INITIAL_SPLIT="${2:-train}"

python3 capture_gesture_dataset.py \
  --data "${DATA_CONFIG}" \
  --split "${INITIAL_SPLIT}" \
  --camera-index 0 \
  --save-every-frames 8
