#!/usr/bin/env bash

set -euo pipefail

TRAINED_WEIGHTS="${1:-runs/gesture_yolo/custom_gesture_train/weights/best.pt}"
EXPORT_FORMAT="${2:-onnx}"

python3 train_yolo_gestures.py export \
  --model "${TRAINED_WEIGHTS}" \
  --format "${EXPORT_FORMAT}" \
  --imgsz 640 \
  --device cpu
