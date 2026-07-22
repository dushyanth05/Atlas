#!/usr/bin/env bash

set -euo pipefail

DATA_CONFIG="${1:-gesture_dataset.template.yaml}"
MODEL_CHECKPOINT="${2:-yolov8n.pt}"

python3 train_yolo_gestures.py train \
  --data "${DATA_CONFIG}" \
  --model "${MODEL_CHECKPOINT}" \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device mps \
  --project runs/gesture_yolo \
  --name custom_gesture_train
