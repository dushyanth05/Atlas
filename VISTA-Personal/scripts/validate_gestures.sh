#!/usr/bin/env bash

set -euo pipefail

DATA_CONFIG="${1:-gesture_dataset.template.yaml}"
TRAINED_WEIGHTS="${2:-runs/gesture_yolo/custom_gesture_train/weights/best.pt}"

python3 train_yolo_gestures.py val \
  --data "${DATA_CONFIG}" \
  --model "${TRAINED_WEIGHTS}" \
  --imgsz 640 \
  --device mps
