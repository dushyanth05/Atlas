from pathlib import Path
from typing import List

import cv2
from ultralytics import YOLO


FRAME_WIDTH = 960
FRAME_HEIGHT = 540
DEFAULT_MODEL = "runs/gesture_yolo/custom_gesture_train/weights/best.pt"


def open_camera():
    candidates = [
        (0, cv2.CAP_AVFOUNDATION),
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_AVFOUNDATION),
        (1, cv2.CAP_ANY),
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
    raise RuntimeError("Could not open webcam.")


def class_names(model: YOLO) -> List[str]:
    names = model.names
    if isinstance(names, dict):
        return [names[idx] for idx in sorted(names)]
    return list(names)


def main() -> None:
    model_path = Path(DEFAULT_MODEL)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    names = class_names(model)
    cap = open_camera()
    window_name = "YOLO Gesture Inference"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, FRAME_WIDTH, FRAME_HEIGHT)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            results = model.predict(frame, imgsz=640, conf=0.4, verbose=False)
            annotated = results[0].plot()

            cv2.rectangle(annotated, (16, 16), (FRAME_WIDTH - 16, 86), (28, 34, 42), -1)
            cv2.rectangle(annotated, (16, 16), (FRAME_WIDTH - 16, 86), (120, 220, 255), 2)
            cv2.putText(annotated, "YOLO Gesture Inference Workspace", (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.putText(annotated, f"Classes: {', '.join(names)}", (32, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
