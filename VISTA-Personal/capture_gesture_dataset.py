import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import yaml


FRAME_WIDTH = 960
FRAME_HEIGHT = 540

mp_hands = mp.solutions.hands


class HandPrelabeler:
    def __init__(self) -> None:
        self.detector = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect_boxes(self, frame_bgr) -> List[Tuple[float, float, float, float]]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.process(frame_rgb)
        boxes: List[Tuple[float, float, float, float]] = []
        if not result.multi_hand_landmarks:
            return boxes

        for hand_landmarks in result.multi_hand_landmarks:
            xs = [min(max(landmark.x, 0.0), 1.0) for landmark in hand_landmarks.landmark]
            ys = [min(max(landmark.y, 0.0), 1.0) for landmark in hand_landmarks.landmark]
            min_x = max(0.0, min(xs) - 0.04)
            min_y = max(0.0, min(ys) - 0.04)
            max_x = min(1.0, max(xs) + 0.04)
            max_y = min(1.0, max(ys) + 0.04)
            boxes.append((min_x, min_y, max_x, max_y))
        return boxes

    def close(self) -> None:
        self.detector.close()


def load_data_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid dataset config: {config_path}")
    return config


def dataset_paths(config: Dict, split: str) -> Tuple[Path, Path]:
    dataset_root = Path(config["path"]).expanduser()
    images_subdir = config[split]
    images_dir = dataset_root / images_subdir
    labels_dir = dataset_root / images_subdir.replace("images/", "labels/", 1)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    return images_dir, labels_dir


def open_camera(camera_index: int):
    candidates = [
        (camera_index, cv2.CAP_AVFOUNDATION),
        (camera_index, cv2.CAP_ANY),
        (0, cv2.CAP_AVFOUNDATION),
        (0, cv2.CAP_ANY),
    ]
    for index, backend in candidates:
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    raise RuntimeError("Could not open webcam for capture.")


def next_capture_index(images_dir: Path) -> int:
    max_index = -1
    for image_path in images_dir.glob("*.jpg"):
        stem = image_path.stem
        suffix = stem.split("_")[-1]
        if suffix.isdigit():
            max_index = max(max_index, int(suffix))
    return max_index + 1


def save_sample(
    frame,
    images_dir: Path,
    labels_dir: Path,
    label_name: str,
    label_index: int,
    boxes: List[Tuple[float, float, float, float]],
    sample_index: int,
) -> int:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{label_name}_{timestamp}_{sample_index:06d}"
    image_path = images_dir / f"{filename}.jpg"
    label_path = labels_dir / f"{filename}.txt"
    cv2.imwrite(str(image_path), frame)
    label_lines = []
    for min_x, min_y, max_x, max_y in boxes:
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        width = max_x - min_x
        height = max_y - min_y
        label_lines.append(f"{label_index} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    label_path.write_text("\n".join(label_lines), encoding="utf-8")
    return sample_index + 1


def draw_prelabel_boxes(frame, boxes: List[Tuple[float, float, float, float]], label_name: str) -> None:
    for min_x, min_y, max_x, max_y in boxes:
        left = int(min_x * FRAME_WIDTH)
        top = int(min_y * FRAME_HEIGHT)
        right = int(max_x * FRAME_WIDTH)
        bottom = int(max_y * FRAME_HEIGHT)
        cv2.rectangle(frame, (left, top), (right, bottom), (120, 255, 180), 2)
        cv2.putText(frame, label_name, (left, max(24, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 180), 2)


def draw_overlay(
    frame,
    labels: List[str],
    current_label_index: int,
    split: str,
    recording: bool,
    sample_index: int,
    save_every_frames: int,
    saved_count: int,
    prelabel_enabled: bool,
    detected_boxes: int,
) -> None:
    cv2.rectangle(frame, (16, 16), (FRAME_WIDTH - 16, 180), (28, 34, 42), -1)
    cv2.rectangle(frame, (16, 16), (FRAME_WIDTH - 16, 180), (120, 220, 255), 2)
    status = "REC" if recording else "PAUSED"
    cv2.putText(frame, "YOLO Gesture Capture", (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Status: {status}", (32, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 120), 2)
    cv2.putText(frame, f"Split: {split}", (220, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 220, 255), 2)
    cv2.putText(frame, f"Current label: {labels[current_label_index]}", (32, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 255, 190), 2)
    cv2.putText(frame, f"Saved: {saved_count}", (32, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)
    cv2.putText(frame, f"Next index: {sample_index:06d}", (170, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)
    cv2.putText(frame, f"Auto-save every {save_every_frames} frames", (360, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)
    prelabel_status = "ON" if prelabel_enabled else "OFF"
    cv2.putText(frame, f"Prelabels: {prelabel_status} ({detected_boxes} boxes)", (620, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)
    cv2.putText(frame, "Space: start/stop  S: save once  P: prelabels  [ / ]: label  T/V/E: split  ESC: quit", (32, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1)

    labels_panel_top = 196
    panel_height = 28 + (len(labels) * 26)
    cv2.rectangle(frame, (16, labels_panel_top), (330, labels_panel_top + panel_height), (28, 34, 42), -1)
    cv2.rectangle(frame, (16, labels_panel_top), (330, labels_panel_top + panel_height), (120, 220, 255), 2)
    cv2.putText(frame, "Labels", (30, labels_panel_top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y = labels_panel_top + 50
    for idx, label in enumerate(labels):
        color = (190, 255, 190) if idx == current_label_index else (220, 220, 220)
        cv2.putText(frame, f"{idx + 1}. {label}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        y += 24


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture gesture images for YOLO labeling.")
    parser.add_argument("--data", default="gesture_dataset.template.yaml", help="Path to YOLO dataset YAML file.")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Initial dataset split.")
    parser.add_argument("--camera-index", type=int, default=0, help="Preferred webcam index.")
    parser.add_argument("--save-every-frames", type=int, default=8, help="Save one sample every N frames while recording.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_data_config(Path(args.data))
    labels = config.get("names")
    if not isinstance(labels, list) or not labels:
        raise ValueError("Dataset config must define a non-empty 'names' list.")

    split = args.split
    images_dir, labels_dir = dataset_paths(config, split)
    sample_index = next_capture_index(images_dir)
    current_label_index = 0
    recording = False
    frame_counter = 0
    saved_count = 0
    prelabel_enabled = True

    cap = open_camera(args.camera_index)
    prelabeler = HandPrelabeler()
    window_name = "YOLO Gesture Capture"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, FRAME_WIDTH, FRAME_HEIGHT)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            frame_counter += 1
            detected_boxes = prelabeler.detect_boxes(frame) if prelabel_enabled else []

            if recording and frame_counter % args.save_every_frames == 0:
                sample_index = save_sample(
                    frame,
                    images_dir,
                    labels_dir,
                    labels[current_label_index],
                    current_label_index,
                    detected_boxes,
                    sample_index,
                )
                saved_count += 1

            draw_prelabel_boxes(frame, detected_boxes, labels[current_label_index])

            draw_overlay(
                frame,
                labels,
                current_label_index,
                split,
                recording,
                sample_index,
                args.save_every_frames,
                saved_count,
                prelabel_enabled,
                len(detected_boxes),
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break
            if key == ord(" "):
                recording = not recording
            elif key in (ord("s"), ord("S")):
                sample_index = save_sample(
                    frame,
                    images_dir,
                    labels_dir,
                    labels[current_label_index],
                    current_label_index,
                    detected_boxes,
                    sample_index,
                )
                saved_count += 1
            elif key in (ord("p"), ord("P")):
                prelabel_enabled = not prelabel_enabled
            elif key == ord("["):
                current_label_index = (current_label_index - 1) % len(labels)
            elif key == ord("]"):
                current_label_index = (current_label_index + 1) % len(labels)
            elif ord("1") <= key <= ord(str(min(9, len(labels)))):
                current_label_index = key - ord("1")
            elif key in (ord("t"), ord("T")):
                split = "train"
                images_dir, labels_dir = dataset_paths(config, split)
                sample_index = next_capture_index(images_dir)
            elif key in (ord("v"), ord("V")):
                split = "val"
                images_dir, labels_dir = dataset_paths(config, split)
                sample_index = next_capture_index(images_dir)
            elif key in (ord("e"), ord("E")):
                split = "test"
                images_dir, labels_dir = dataset_paths(config, split)
                sample_index = next_capture_index(images_dir)
    finally:
        cap.release()
        prelabeler.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
