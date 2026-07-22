# Hand Recognition Demo

This project is now a focused MediaPipe hand-recognition demo. The network-design whiteboard, voice commands, and gesture-driven mouse controls have been removed.

## What it does

- Opens your webcam
- Detects up to two hands with MediaPipe Hand Landmarker
- Draws landmarks on the video feed
- Highlights the index fingertip
- Classifies simple poses and modes such as `POINTER`, `PINCH`, `TRACKING`, `SCROLL`, `KEYBOARD`, `WINDOW_SWITCH`, `GAME`, `SPACE_GAME`, and `SNAKE_GAME`
- Lets you switch modes with keyboard keys `2`-`7`
- Includes a `GAME` mode with flying fruit targets, bombs, and a right-hand gun control
- Includes a `SPACE_GAME` mode with a retro side-scrolling ship, limited ammo, and collectible ammo packs
- Includes a `SNAKE_GAME` mode with Nokia-style levels controlled by right-thumb direction
- Lets you use a right-hand open -> close -> open sequence, then move left or right to switch macOS windows in that direction
- Lets you use a both-hands close -> open -> close sequence to open the macOS applications page

## Setup

1. Activate the virtual environment:

```bash
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the MediaPipe model bundle and save it in the project root as:

```text
hand_landmarker.task
```

4. Run the demo:

```bash
python app.py
```

## YOLO Gesture Training

If you want to replace the gesture logic with a trainable YOLO model, this repo now includes a separate training path.

### Files

- `train_yolo_gestures.py`: main Python entrypoint for dataset validation, training, validation, and export
- `capture_gesture_dataset.py`: webcam capture tool for collecting gesture images
- `gesture_dataset.template.yaml`: YOLO dataset config template
- `scripts/capture_gestures.sh`: capture wrapper
- `scripts/prepare_gesture_dataset.py`: creates the expected YOLO folder structure
- `scripts/train_gestures.sh`: training wrapper
- `scripts/validate_gestures.sh`: validation wrapper
- `scripts/export_gesture_model.sh`: export wrapper

### 1. Install training dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare dataset folders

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

### 3. Label your gestures in YOLO format

Before labeling, you can collect images from your webcam:

```bash
bash scripts/capture_gestures.sh gesture_dataset.template.yaml train
```

Controls inside the capture window:

- `Space`: start or stop auto-capture
- `S`: save one image immediately
- `P`: toggle MediaPipe-assisted hand box prelabels on or off
- `[` and `]`: switch current gesture label
- `1` to `9`: jump directly to a label index
- `T`: switch to `train`
- `V`: switch to `val`
- `E`: switch to `test`
- `ESC`: quit

The capture tool writes:

- images to `datasets/gestures/images/<split>/`
- MediaPipe-assisted YOLO box labels to `datasets/gestures/labels/<split>/`

The generated labels are starter boxes, not final ground truth. You should still review and correct them in a YOLO labeling tool.

Each image needs a matching label file with normalized bounding boxes:

```text
class_id center_x center_y width height
```

Example gesture classes in `gesture_dataset.template.yaml`:

- `open_palm`
- `closed_fist`
- `pointer`
- `pinch`
- `open_close_open`
- `close_open_close`

You should replace these with your own final gesture list if needed.

### 4. Review dataset config

```bash
python3 train_yolo_gestures.py summary --data gesture_dataset.template.yaml
```

If your dataset lives somewhere else, copy `gesture_dataset.template.yaml` and update:

- `path`
- `train`
- `val`
- `test`
- `names`

### 5. Train the model

```bash
bash scripts/train_gestures.sh gesture_dataset.template.yaml yolov8n.pt
```

Or run the Python entrypoint directly:

```bash
python3 train_yolo_gestures.py train \
  --data gesture_dataset.template.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device mps
```

Notes:

- On Apple Silicon, `--device mps` is usually the right starting point.
- On CPU-only systems, use `--device cpu`.
- For NVIDIA GPUs, use `--device 0`.

### 6. Validate the trained model

```bash
bash scripts/validate_gestures.sh gesture_dataset.template.yaml runs/gesture_yolo/custom_gesture_train/weights/best.pt
```

### 7. Export the trained model

```bash
bash scripts/export_gesture_model.sh runs/gesture_yolo/custom_gesture_train/weights/best.pt onnx
```

### Recommended training approach

For gesture recognition, YOLO works best if you start with static gesture classes first:

- `open_palm`
- `closed_fist`
- `pointer`
- `pinch`

Then build dynamic gestures like `open -> close -> open` as application-side state machines on top of those predictions.

That is usually more reliable than training sequence gestures as a single detection label from the start.

## macOS permissions

Camera access must be enabled under `Privacy & Security` > `Camera`.
If you want keyboard and mouse events through `pyautogui`, enable `Terminal` or your IDE under `Privacy & Security` > `Accessibility`.

## Controls

- Hold a hand in front of the camera to see landmarks and pose classification
- `SCROLL` is the default mode
- In `SCROLL`, raise your right index finger, keep middle/ring/pinky folded, and rotate the thumb/index angle upward or downward to change macOS output volume
- Press keyboard keys `2`, `3`, `4`, `5`, `6`, or `7` to switch to `SCROLL`, `KEYBOARD`, `WINDOW_SWITCH`, `GAME`, `SPACE_GAME`, or `SNAKE_GAME`
- In `WINDOW_SWITCH`, the window-swap gesture is the only active system-control gesture
- In `GAME`, aim the gun with your right index finger and move your thumb to fire; avoid bombs because hitting one blasts and resets the score to zero
- In `SPACE_GAME`, open your right hand to fly, close your fist to fly and shoot, and collect drifting ammo packs to refill ammo
- In `SNAKE_GAME`, point your right thumb up, down, left, or right to steer through Nokia-style levels
- Open your right hand, close it, then open it again; after that, move right for the previous macOS window or left for the next one
- Close both hands, open both hands, then close both hands again to open the macOS applications page
- In `KEYBOARD` mode, do two quick pinches with the right hand to send `space`
- After a window switch, there is a 2 second delay before the next window-switch gesture can fire
- After opening the applications page, there is a 2 second delay before that gesture can fire again
- Press `ESC`: quit

## Common blockers

- `hand_landmarker.task` missing: the app falls back to classic MediaPipe Hands
- macOS camera permission blocked: allow Terminal or your IDE to access the camera
- If keyboard, mouse, volume, or window switching does not work, grant Accessibility/Automation permission to Terminal or your IDE if macOS prompts for it
- low light: gesture detection will feel unstable
- thresholds may need tuning depending on camera distance
