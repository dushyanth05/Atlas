# Deep Learning Workspace

This workspace is separate from the root MediaPipe app. The root project keeps the current MediaPipe-based gesture logic, and this folder is the YOLO/deep-learning workspace for custom gesture training and future inference.

## Files

- `app_yolo.py`: webcam inference entrypoint for a trained YOLO gesture model
- `train_yolo_gestures.py`: dataset validation, training, validation, and export
- `capture_gesture_dataset.py`: webcam capture tool for collecting gesture images
- `gesture_dataset.template.yaml`: YOLO dataset config template
- `scripts/prepare_gesture_dataset.py`: creates the expected dataset folders
- `scripts/capture_gestures.sh`: capture wrapper
- `scripts/train_gestures.sh`: training wrapper
- `scripts/validate_gestures.sh`: validation wrapper
- `scripts/export_gesture_model.sh`: export wrapper

## Setup

```bash
cd deep_learning_workspace
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Prepare folders:

```bash
python3 scripts/prepare_gesture_dataset.py
```

This creates:

```text
datasets/gestures/
  images/train
  images/val
  images/test
  labels/train
  labels/val
  labels/test
```

## Capture

Collect images:

```bash
bash scripts/capture_gestures.sh gesture_dataset.template.yaml train
```

Capture controls:

- `Space`: start or stop auto-capture
- `S`: save one image immediately
- `P`: toggle MediaPipe-assisted hand box prelabels
- `[` and `]`: switch current gesture label
- `1` to `9`: jump directly to a label index
- `T`: switch to `train`
- `V`: switch to `val`
- `E`: switch to `test`
- `ESC`: quit

The capture tool writes:

- images to `datasets/gestures/images/<split>/`
- MediaPipe-assisted YOLO labels to `datasets/gestures/labels/<split>/`

Review and correct those labels in your annotation tool before training.

## Training

Check dataset config:

```bash
python3 train_yolo_gestures.py summary --data gesture_dataset.template.yaml
```

Train:

```bash
bash scripts/train_gestures.sh gesture_dataset.template.yaml yolov8n.pt
```

Validate:

```bash
bash scripts/validate_gestures.sh gesture_dataset.template.yaml runs/gesture_yolo/custom_gesture_train/weights/best.pt
```

Export:

```bash
bash scripts/export_gesture_model.sh runs/gesture_yolo/custom_gesture_train/weights/best.pt onnx
```

## Inference

After training, place your weights at:

```text
runs/gesture_yolo/custom_gesture_train/weights/best.pt
```

Then run:

```bash
python3 app_yolo.py
```

## Recommended class strategy

Train static gestures first:

- `open_palm`
- `closed_fist`
- `pointer`
- `pinch`

Then implement motion gestures like `open -> close -> open` in application logic using YOLO predictions over time.
