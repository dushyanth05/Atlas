import math
import os
import platform
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

TEMP_CACHE_DIR = os.path.join(tempfile.gettempdir(), "gesture-hand-cache")
os.makedirs(TEMP_CACHE_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(TEMP_CACHE_DIR, "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", TEMP_CACHE_DIR)

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
PINCH_THRESHOLD = 0.045
VOLUME_GESTURE_MIN_SPAN = 0.08
VOLUME_ANGLE_MIN = -60.0
VOLUME_ANGLE_MAX = 80.0
WINDOW_SWITCH_MOVE_THRESHOLD = 0.03
WINDOW_SWITCH_RESET_THRESHOLD = 0.015
WINDOW_SWITCH_COOLDOWN = 2.0
APPLICATIONS_GESTURE_COOLDOWN = 2.0
DOUBLE_PINCH_INTERVAL = 0.8
KEY_PRESS_COOLDOWN = 2.0
SCROLL_COOLDOWN = 0.15
CURSOR_SMOOTHING = 0.7
RIGHT_CLICK_HOLD_SECONDS = 2.0
DRAG_START_THRESHOLD = 24
MODE_BUTTON_WIDTH = 170
MODE_BUTTON_HEIGHT = 36
MODE_BUTTON_GAP = 10
MODE_BUTTON_TOP = 140
MODE_BUTTON_LEFT = 20
MODE_BUTTON_COLUMNS = 3
MODE_BUTTON_ROW_GAP = 8
ZOOM_DISTANCE_THRESHOLD = 0.035
ZOOM_COOLDOWN = 0.2
GAME_MAX_FRUITS = 6
GAME_SPAWN_INTERVAL = 0.75
GAME_BOMB_CHANCE = 0.2
GAME_GRAVITY = 620.0
GAME_FRUIT_OFFSCREEN_MARGIN = 90
GAME_CUT_LIFETIME = 0.9
GAME_BOMB_BLAST_LIFETIME = 0.7
GAME_BULLET_SPEED = 980.0
GAME_BULLET_RADIUS = 5
GAME_BULLET_FIRE_INTERVAL = 0.18
GAME_BULLET_LIFETIME = 1.1
GAME_GUN_MUZZLE_DISTANCE = 58.0
GAME_THUMB_TRIGGER_MOVE_THRESHOLD = 16.0
SPACE_SHIP_RADIUS = 18
SPACE_BULLET_SPEED = 520.0
SPACE_BULLET_FIRE_INTERVAL = 0.22
SPACE_ENEMY_SPAWN_INTERVAL = 0.85
SPACE_ENEMY_SPEED_MIN = 170.0
SPACE_ENEMY_SPEED_MAX = 260.0
SPACE_MAX_ENEMIES = 7
SPACE_HIT_COOLDOWN = 1.0
SPACE_STARTING_LIVES = 3
SPACE_MAX_AMMO = 12
SPACE_STARTING_AMMO = 8
SPACE_AMMO_SPAWN_INTERVAL = 4.0
SPACE_MAX_AMMO_PACKS = 2
SPACE_AMMO_RADIUS = 13
SNAKE_CELL_SIZE = 18
SNAKE_COLS = 32
SNAKE_ROWS = 22
SNAKE_BOARD_LEFT = (FRAME_WIDTH - (SNAKE_COLS * SNAKE_CELL_SIZE)) // 2
SNAKE_BOARD_TOP = 84
SNAKE_START_LENGTH = 5
SNAKE_LEVEL_SCORE_STEP = 5
SNAKE_MAX_LEVEL = 6
SNAKE_MOVE_INTERVAL_START = 0.19
SNAKE_MOVE_INTERVAL_MIN = 0.075
SNAKE_THUMB_DIRECTION_THRESHOLD = 22.0

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

FRUIT_TYPES = [
    ("APPLE", (40, 60, 220)),
    ("ORANGE", (20, 140, 255)),
    ("LEMON", (40, 225, 245)),
    ("LIME", (70, 200, 70)),
    ("PLUM", (170, 70, 170)),
    ("MELON", (95, 185, 120)),
]


@dataclass
class DetectionResult:
    hand_landmarks: List
    handedness: List[str]


@dataclass
class KeyboardStatus:
    active: bool
    key: Optional[str]
    direction: str
    message: str


@dataclass
class MouseStatus:
    active: bool
    dragging: bool
    message: str
    cursor_x: int
    cursor_y: int


@dataclass
class ScrollStatus:
    active: bool
    direction: str
    message: str
    level: int


@dataclass
class WindowStatus:
    active: bool
    direction: str
    message: str


@dataclass
class GameFruit:
    fruit_id: int
    name: str
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    color: Tuple[int, int, int]
    cut: bool = False
    cut_at: float = 0.0
    split_dx: float = 1.0
    split_dy: float = 0.0
    is_bomb: bool = False


@dataclass
class GameBullet:
    bullet_id: int
    x: float
    y: float
    vx: float
    vy: float
    created_at: float


@dataclass
class GameStatus:
    active: bool
    pointer_active: bool
    message: str
    pointer_x: int
    pointer_y: int
    aim_dx: float
    aim_dy: float
    score: int
    fruit_count: int
    hit_count: int
    bomb_count: int
    bomb_hit: bool


@dataclass
class SpaceBullet:
    bullet_id: int
    x: float
    y: float
    vx: float


@dataclass
class SpaceEnemy:
    enemy_id: int
    x: float
    y: float
    vx: float
    radius: int


@dataclass
class SpaceAmmo:
    ammo_id: int
    x: float
    y: float
    vx: float
    radius: int


@dataclass
class SpaceGameStatus:
    active: bool
    hand_active: bool
    message: str
    score: int
    lives: int
    ammo: int
    enemy_count: int
    ammo_pack_count: int


@dataclass
class SnakeGameStatus:
    active: bool
    hand_active: bool
    message: str
    score: int
    level: int
    length: int
    direction: str
    game_over: bool


@dataclass
class ModeUiStatus:
    selected_mode: Optional[str]
    message: Optional[str]
    pinch_consumed: bool
    hovered_mode: Optional[str]


class ModeState:
    def __init__(self) -> None:
        self.mode_order = ["SCROLL", "KEYBOARD", "WINDOW_SWITCH", "GAME", "SPACE_GAME", "SNAKE_GAME"]
        self.mode_index = 0
        self.mode_ui_pinch_active = False
        self.window_switch_stage = "IDLE"
        self.window_switch_anchor_x = 0.0
        self.window_switch_ready = False
        self.last_window_switch_at = 0.0
        self.applications_stage = "IDLE"
        self.last_applications_at = 0.0
        self.right_hand_pinch_active = False
        self.last_right_hand_pinch_at = 0.0
        self.last_key_press_at = 0.0
        self.last_scroll_at = 0.0
        self.mouse_pinch_active = False
        self.mouse_pinch_started_at = 0.0
        self.mouse_pinch_anchor_x = 0
        self.mouse_pinch_anchor_y = 0
        self.mouse_right_click_fired = False
        self.mouse_zoom_active = False
        self.mouse_zoom_anchor_distance = 0.0
        self.last_zoom_at = 0.0
        self.game_fruits: List[GameFruit] = []
        self.game_bullets: List[GameBullet] = []
        self.game_next_fruit_id = 1
        self.game_next_bullet_id = 1
        self.game_score = 0
        self.game_last_spawn_at = 0.0
        self.game_last_update_at = 0.0
        self.game_last_bullet_at = 0.0
        self.game_aim_dx = math.cos(math.radians(-28.0))
        self.game_aim_dy = math.sin(math.radians(-28.0))
        self.game_previous_thumb_relative: Optional[Tuple[int, int]] = None
        self.space_ship_x = 120.0
        self.space_ship_y = FRAME_HEIGHT / 2
        self.space_score = 0
        self.space_lives = SPACE_STARTING_LIVES
        self.space_ammo = SPACE_STARTING_AMMO
        self.space_bullets: List[SpaceBullet] = []
        self.space_enemies: List[SpaceEnemy] = []
        self.space_ammo_packs: List[SpaceAmmo] = []
        self.space_next_bullet_id = 1
        self.space_next_enemy_id = 1
        self.space_next_ammo_id = 1
        self.space_last_update_at = 0.0
        self.space_last_spawn_at = 0.0
        self.space_last_ammo_spawn_at = 0.0
        self.space_last_fire_at = 0.0
        self.space_last_hit_at = 0.0
        self.snake_cells: List[Tuple[int, int]] = []
        self.snake_food = (SNAKE_COLS // 2 + 6, SNAKE_ROWS // 2)
        self.snake_obstacles: List[Tuple[int, int]] = []
        self.snake_direction = (1, 0)
        self.snake_next_direction = (1, 0)
        self.snake_score = 0
        self.snake_level = 1
        self.snake_last_step_at = 0.0
        self.snake_game_over = False
        self.snake_game_over_at = 0.0
        self.last_mode_message = "Scroll mode"

    def mode_label(self) -> str:
        return self.mode_order[self.mode_index]

    def is_keyboard_mode(self) -> bool:
        return self.mode_label() == "KEYBOARD"

    def is_mouse_mode(self) -> bool:
        return self.mode_label() == "MOUSE_TOUCH"

    def is_scroll_mode(self) -> bool:
        return self.mode_label() == "SCROLL"

    def is_window_mode(self) -> bool:
        return self.mode_label() == "WINDOW_SWITCH"

    def is_game_mode(self) -> bool:
        return self.mode_label() == "GAME"

    def is_space_game_mode(self) -> bool:
        return self.mode_label() == "SPACE_GAME"

    def is_snake_game_mode(self) -> bool:
        return self.mode_label() == "SNAKE_GAME"

    def is_camera_game_mode(self) -> bool:
        return self.is_game_mode() or self.is_space_game_mode() or self.is_snake_game_mode()

    def cycle_mode(self) -> str:
        self.mode_index = (self.mode_index + 1) % len(self.mode_order)
        self.last_mode_message = f"{self.mode_label()} mode enabled"
        return self.last_mode_message

    def set_mode(self, label: str) -> str:
        previous_mode = self.mode_label()
        if label in self.mode_order:
            self.mode_index = self.mode_order.index(label)
        if previous_mode != self.mode_label():
            if self.mode_label() == "GAME":
                self.game_last_update_at = 0.0
                self.game_last_spawn_at = 0.0
                self.game_last_bullet_at = 0.0
                self.game_bullets = []
                self.game_previous_thumb_relative = None
            elif self.mode_label() == "SPACE_GAME":
                self.space_last_update_at = 0.0
                self.space_last_spawn_at = 0.0
                self.space_last_ammo_spawn_at = 0.0
                self.space_last_fire_at = 0.0
            elif self.mode_label() == "SNAKE_GAME":
                reset_snake_game(self)
        self.last_mode_message = f"{self.mode_label()} mode enabled"
        return self.last_mode_message


def ensure_model_exists() -> None:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Missing model file: {MODEL_PATH}. Download the MediaPipe Hand Landmarker model "
            "and place it in the project root."
        )


def open_camera():
    candidates = [
        (CAMERA_INDEX, cv2.CAP_AVFOUNDATION),
        (CAMERA_INDEX, cv2.CAP_ANY),
        (1, cv2.CAP_AVFOUNDATION),
        (1, cv2.CAP_ANY),
    ]
    attempted = []

    for index, backend in candidates:
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                return cap, f"Camera ready: index={index}, backend={backend}"
        attempted.append(f"index={index}, backend={backend}")
        cap.release()

    raise RuntimeError(
        "Could not open webcam. Tried: " + ", ".join(attempted) +
        ". Check camera permission and whether another app is using the camera."
    )


def camera_status_frame(message: str, width: int, height: int) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (18, 20, 26)
    cv2.putText(frame, "Camera Feed", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    lines = [
        "Camera unavailable",
        message[:70],
        "Check camera permission in system settings.",
    ]
    y = 92
    for line in lines:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1)
        y += 34
    return frame


class TaskHandDetector:
    def __init__(self) -> None:
        ensure_model_exists()
        base_options = python.BaseOptions(
            model_asset_path=MODEL_PATH,
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> DetectionResult:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        handedness = []
        for categories in result.handedness or []:
            if categories:
                handedness.append(categories[0].category_name.upper())
            else:
                handedness.append("UNKNOWN")
        return DetectionResult(hand_landmarks=result.hand_landmarks or [], handedness=handedness)

    def close(self) -> None:
        self.detector.close()


class SolutionsHandDetector:
    def __init__(self) -> None:
        self.detector = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> DetectionResult:
        del timestamp_ms
        result = self.detector.process(rgb_frame)
        hands = []
        handedness = []
        if result.multi_hand_landmarks:
            for idx, landmarks in enumerate(result.multi_hand_landmarks):
                hands.append(list(landmarks.landmark))
                if result.multi_handedness and idx < len(result.multi_handedness) and result.multi_handedness[idx].classification:
                    handedness.append(result.multi_handedness[idx].classification[0].label.upper())
                else:
                    handedness.append("UNKNOWN")
        return DetectionResult(hand_landmarks=hands, handedness=handedness)

    def close(self) -> None:
        self.detector.close()


def create_detector():
    try:
        return TaskHandDetector()
    except Exception as exc:
        print(f"Task API unavailable, falling back to MediaPipe Hands: {exc}")
        return SolutionsHandDetector()


def hand_label(result: DetectionResult, idx: int) -> str:
    if idx < len(result.handedness):
        return result.handedness[idx]
    return "UNKNOWN"


def mirrored_handedness(label: str) -> str:
    if label == "LEFT":
        return "RIGHT"
    if label == "RIGHT":
        return "LEFT"
    return label


def right_hand_index(result: DetectionResult) -> Optional[int]:
    for idx, label in enumerate(result.handedness):
        if mirrored_handedness(label) == "RIGHT":
            return idx
    return None


def left_hand_index(result: DetectionResult) -> Optional[int]:
    for idx, label in enumerate(result.handedness):
        if mirrored_handedness(label) == "LEFT":
            return idx
    return None


def dist(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def finger_extended(hand_landmarks, tip_idx: int, pip_idx: int) -> bool:
    return hand_landmarks[tip_idx].y < hand_landmarks[pip_idx].y


def is_pinch(hand_landmarks, threshold: float = PINCH_THRESHOLD) -> bool:
    return dist(hand_landmarks[4], hand_landmarks[8]) < threshold


def is_pointer(hand_landmarks) -> bool:
    index_up = finger_extended(hand_landmarks, 8, 6)
    middle_up = finger_extended(hand_landmarks, 12, 10)
    ring_up = finger_extended(hand_landmarks, 16, 14)
    pinky_up = finger_extended(hand_landmarks, 20, 18)
    return index_up and not middle_up and not ring_up and not pinky_up


def is_two_finger_zoom(hand_landmarks) -> bool:
    index_up = finger_extended(hand_landmarks, 8, 6)
    middle_up = finger_extended(hand_landmarks, 12, 10)
    ring_down = not finger_extended(hand_landmarks, 16, 14)
    pinky_down = not finger_extended(hand_landmarks, 20, 18)
    return index_up and middle_up and ring_down and pinky_down and not is_pinch(hand_landmarks)


def two_finger_zoom_distance(hand_landmarks) -> float:
    return dist(hand_landmarks[8], hand_landmarks[12])


def classify_hand_pose(hand_landmarks) -> str:
    if is_pinch(hand_landmarks):
        return "PINCH"
    if is_pointer(hand_landmarks):
        return "POINTER"
    return "TRACKING"


def is_closed_hand(hand_landmarks) -> bool:
    return (
        not finger_extended(hand_landmarks, 8, 6)
        and not finger_extended(hand_landmarks, 12, 10)
        and not finger_extended(hand_landmarks, 16, 14)
        and not finger_extended(hand_landmarks, 20, 18)
    )


def is_open_palm(hand_landmarks) -> bool:
    return (
        finger_extended(hand_landmarks, 8, 6)
        and finger_extended(hand_landmarks, 12, 10)
        and finger_extended(hand_landmarks, 16, 14)
        and finger_extended(hand_landmarks, 20, 18)
        and dist(hand_landmarks[4], hand_landmarks[8]) >= VOLUME_GESTURE_MIN_SPAN
    )


def is_open_hand_relaxed(hand_landmarks) -> bool:
    extended_count = sum(
        (
            finger_extended(hand_landmarks, 8, 6),
            finger_extended(hand_landmarks, 12, 10),
            finger_extended(hand_landmarks, 16, 14),
            finger_extended(hand_landmarks, 20, 18),
        )
    )
    return extended_count >= 3 and not is_pinch(hand_landmarks)


def is_volume_gesture(hand_landmarks) -> bool:
    index_up = finger_extended(hand_landmarks, 8, 6)
    middle_down = not finger_extended(hand_landmarks, 12, 10)
    ring_down = not finger_extended(hand_landmarks, 16, 14)
    pinky_down = not finger_extended(hand_landmarks, 20, 18)
    thumb_index_span = dist(hand_landmarks[4], hand_landmarks[8])
    return index_up and middle_down and ring_down and pinky_down and thumb_index_span >= VOLUME_GESTURE_MIN_SPAN


def thumb_index_angle(hand_landmarks) -> float:
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    dx = abs(index_tip.x - thumb_tip.x)
    dy = thumb_tip.y - index_tip.y
    return math.degrees(math.atan2(dy, dx + 1e-6))


def angle_to_level(angle: float) -> int:
    clipped = max(VOLUME_ANGLE_MIN, min(VOLUME_ANGLE_MAX, angle))
    level = np.interp(clipped, [VOLUME_ANGLE_MIN, VOLUME_ANGLE_MAX], [0, 100])
    return int(round(float(level)))


def hand_center_x(hand_landmarks) -> float:
    indices = (0, 5, 9, 13, 17)
    return sum(hand_landmarks[idx].x for idx in indices) / len(indices)


def hand_center_position(hand_landmarks) -> Tuple[int, int]:
    indices = (0, 5, 9, 13, 17)
    x = sum(hand_landmarks[idx].x for idx in indices) / len(indices)
    y = sum(hand_landmarks[idx].y for idx in indices) / len(indices)
    return int(np.clip(x, 0.0, 1.0) * FRAME_WIDTH), int(np.clip(y, 0.0, 1.0) * FRAME_HEIGHT)


def right_hand_pose(result: DetectionResult) -> Tuple[Optional[str], Optional[float]]:
    right_idx = right_hand_index(result)
    if right_idx is None:
        return None, None

    hand_landmarks = result.hand_landmarks[right_idx]
    center_x = hand_center_x(hand_landmarks)
    if is_open_palm(hand_landmarks):
        return "OPEN", center_x
    if is_closed_hand(hand_landmarks):
        return "CLOSED", center_x
    return "OTHER", center_x


def mode_button_rects() -> List[Tuple[str, Tuple[int, int, int, int]]]:
    modes = ["SCROLL", "KEYBOARD", "WINDOW_SWITCH", "GAME", "SPACE_GAME", "SNAKE_GAME"]
    rects = []
    for idx, mode in enumerate(modes):
        row = idx // MODE_BUTTON_COLUMNS
        column = idx % MODE_BUTTON_COLUMNS
        left = MODE_BUTTON_LEFT + column * (MODE_BUTTON_WIDTH + MODE_BUTTON_GAP)
        top = MODE_BUTTON_TOP + row * (MODE_BUTTON_HEIGHT + MODE_BUTTON_ROW_GAP)
        rects.append((mode, (left, top, left + MODE_BUTTON_WIDTH, top + MODE_BUTTON_HEIGHT)))
    return rects


def mode_ui_bottom() -> int:
    mode_count = len(mode_button_rects())
    row_count = int(math.ceil(mode_count / MODE_BUTTON_COLUMNS))
    return MODE_BUTTON_TOP + (row_count * MODE_BUTTON_HEIGHT) + ((row_count - 1) * MODE_BUTTON_ROW_GAP)


def mode_hotkey(mode: str) -> str:
    mapping = {
        "SCROLL": "2",
        "KEYBOARD": "3",
        "WINDOW_SWITCH": "4",
        "GAME": "5",
        "SPACE_GAME": "6",
        "SNAKE_GAME": "7",
    }
    return mapping.get(mode, "?")


def point_in_rect(x: int, y: int, rect: Tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = rect
    return left <= x <= right and top <= y <= bottom


def process_mode_ui(result: DetectionResult, mode_state: ModeState) -> ModeUiStatus:
    return ModeUiStatus(
        selected_mode=None,
        message=None,
        pinch_consumed=False,
        hovered_mode=None,
    )


def process_mode_hotkey(key: int, mode_state: ModeState) -> Optional[str]:
    key_to_mode = {
        ord("2"): "SCROLL",
        ord("3"): "KEYBOARD",
        ord("4"): "WINDOW_SWITCH",
        ord("5"): "GAME",
        ord("6"): "SPACE_GAME",
        ord("7"): "SNAKE_GAME",
    }
    selected_mode = key_to_mode.get(key)
    if selected_mode is None:
        return None
    return mode_state.set_mode(selected_mode)


def draw_landmarks(frame: np.ndarray, hand_landmarks) -> None:
    landmark_list = [
        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
        for lm in hand_landmarks
    ]
    landmark_proto = landmark_pb2.NormalizedLandmarkList(landmark=landmark_list)
    mp_drawing.draw_landmarks(frame, landmark_proto, mp_hands.HAND_CONNECTIONS)


def fingertip_position(hand_landmarks) -> Tuple[int, int]:
    tip = hand_landmarks[8]
    x = int(np.clip(tip.x, 0.0, 1.0) * FRAME_WIDTH)
    y = int(np.clip(tip.y, 0.0, 1.0) * FRAME_HEIGHT)
    return x, y


def thumb_position(hand_landmarks) -> Tuple[int, int]:
    tip = hand_landmarks[4]
    x = int(np.clip(tip.x, 0.0, 1.0) * FRAME_WIDTH)
    y = int(np.clip(tip.y, 0.0, 1.0) * FRAME_HEIGHT)
    return x, y


class KeyboardController:
    def __init__(self) -> None:
        self.supported = True

    def press(self, key: str) -> bool:
        try:
            pyautogui.press(key)
            return True
        except Exception:
            self.supported = False
            return False


class MouseController:
    def __init__(self) -> None:
        self.supported = True
        self.dragging = False
        self.screen_width, self.screen_height = pyautogui.size()
        self.cursor_x = self.screen_width // 2
        self.cursor_y = self.screen_height // 2

    def move(self, x: int, y: int) -> bool:
        self.cursor_x = int(CURSOR_SMOOTHING * self.cursor_x + (1 - CURSOR_SMOOTHING) * x)
        self.cursor_y = int(CURSOR_SMOOTHING * self.cursor_y + (1 - CURSOR_SMOOTHING) * y)
        try:
            pyautogui.moveTo(self.cursor_x, self.cursor_y)
            return True
        except Exception:
            self.supported = False
            return False

    def mouse_down(self) -> bool:
        try:
            pyautogui.mouseDown()
            self.dragging = True
            return True
        except Exception:
            self.supported = False
            return False

    def mouse_up(self) -> bool:
        try:
            pyautogui.mouseUp()
            self.dragging = False
            return True
        except Exception:
            self.supported = False
            return False

    def scroll(self, amount: int) -> bool:
        try:
            pyautogui.scroll(amount)
            return True
        except Exception:
            self.supported = False
            return False

    def right_click(self) -> bool:
        try:
            pyautogui.click(button="right")
            return True
        except Exception:
            self.supported = False
            return False

    def zoom_in(self) -> bool:
        try:
            pyautogui.hotkey("command", "=")
            return True
        except Exception:
            self.supported = False
            return False

    def zoom_out(self) -> bool:
        try:
            pyautogui.hotkey("command", "-")
            return True
        except Exception:
            self.supported = False
            return False


class VolumeController:
    def __init__(self) -> None:
        self.supported = platform.system() == "Darwin"
        self.last_known_level = 0

    def set_level(self, level: int) -> bool:
        if not self.supported:
            return False

        try:
            target = max(0, min(100, int(level)))
            subprocess.run(
                ["osascript", "-e", f"set volume output volume {target}"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.last_known_level = target
            return True
        except Exception:
            self.supported = False
            return False

    def get_level(self) -> int:
        if not self.supported:
            return self.last_known_level
        completed = subprocess.run(
            ["osascript", "-e", "output volume of (get volume settings)"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.last_known_level = int(completed.stdout.strip())
        return self.last_known_level


class WindowController:
    def __init__(self) -> None:
        self.supported = True

    def next_window(self) -> bool:
        try:
            pyautogui.hotkey("command", "tab")
            return True
        except Exception:
            self.supported = False
            return False

    def previous_window(self) -> bool:
        try:
            pyautogui.hotkey("command", "shift", "tab")
            return True
        except Exception:
            self.supported = False
            return False

    def open_applications_page(self) -> bool:
        commands = [
            ["open", "-a", "Launchpad"],
            ["open", "/System/Applications/Launchpad.app"],
        ]
        for command in commands:
            try:
                subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return True
            except Exception:
                continue
        self.supported = False
        return False


def both_hands_pose(result: DetectionResult) -> str:
    left_idx = left_hand_index(result)
    right_idx = right_hand_index(result)
    if left_idx is None or right_idx is None:
        return "MISSING"

    left_hand = result.hand_landmarks[left_idx]
    right_hand = result.hand_landmarks[right_idx]
    if is_closed_hand(left_hand) and is_closed_hand(right_hand):
        return "CLOSED"
    if is_open_hand_relaxed(left_hand) and is_open_hand_relaxed(right_hand):
        return "OPEN"
    return "OTHER"


def process_window_switch_gesture(
    result: DetectionResult,
    window: WindowController,
    mode_state: ModeState,
) -> Optional[str]:
    now = time.time()
    cooldown_ready = now - mode_state.last_window_switch_at >= WINDOW_SWITCH_COOLDOWN
    pose, center_x = right_hand_pose(result)

    if not cooldown_ready:
        if pose != "OPEN":
            mode_state.window_switch_stage = "IDLE"
            mode_state.window_switch_ready = False
        return None

    if pose == "OPEN":
        if mode_state.window_switch_stage == "IDLE":
            mode_state.window_switch_stage = "OPEN_SEEN"
            mode_state.window_switch_ready = False
        elif mode_state.window_switch_stage == "CLOSED_SEEN":
            mode_state.window_switch_stage = "ARMED"
            mode_state.window_switch_anchor_x = center_x if center_x is not None else 0.0
            mode_state.window_switch_ready = True
        elif mode_state.window_switch_stage == "ARMED" and center_x is not None:
            delta_x = center_x - mode_state.window_switch_anchor_x
            if abs(delta_x) <= WINDOW_SWITCH_RESET_THRESHOLD:
                mode_state.window_switch_ready = True
            if mode_state.window_switch_ready and delta_x >= WINDOW_SWITCH_MOVE_THRESHOLD:
                mode_state.window_switch_ready = False
                mode_state.window_switch_stage = "IDLE"
                mode_state.window_switch_anchor_x = center_x
                mode_state.last_window_switch_at = now
                if window.previous_window():
                    return "Open-close-open palm: moved right, switched to previous macOS window"
                if window.supported:
                    return "Open-close-open palm: moved right, previous-window gesture"
                return "Open-close-open palm preview only: window switch unavailable"
            if mode_state.window_switch_ready and delta_x <= -WINDOW_SWITCH_MOVE_THRESHOLD:
                mode_state.window_switch_ready = False
                mode_state.window_switch_stage = "IDLE"
                mode_state.window_switch_anchor_x = center_x
                mode_state.last_window_switch_at = now
                if window.next_window():
                    return "Open-close-open palm: moved left, switched to next macOS window"
                if window.supported:
                    return "Open-close-open palm: moved left, next-window gesture"
                return "Open-close-open palm preview only: window switch unavailable"
    elif pose == "CLOSED":
        if mode_state.window_switch_stage == "OPEN_SEEN":
            mode_state.window_switch_stage = "CLOSED_SEEN"
        elif mode_state.window_switch_stage != "CLOSED_SEEN":
            mode_state.window_switch_stage = "IDLE"
            mode_state.window_switch_ready = False
    else:
        if mode_state.window_switch_stage != "ARMED":
            mode_state.window_switch_stage = "IDLE"
            mode_state.window_switch_ready = False

    return None


def process_applications_gesture(
    result: DetectionResult,
    window: WindowController,
    mode_state: ModeState,
) -> Optional[str]:
    now = time.time()
    if now - mode_state.last_applications_at < APPLICATIONS_GESTURE_COOLDOWN:
        if both_hands_pose(result) != "CLOSED":
            mode_state.applications_stage = "IDLE"
        return None

    pose = both_hands_pose(result)
    if pose == "CLOSED":
        if mode_state.applications_stage == "IDLE":
            mode_state.applications_stage = "CLOSED_SEEN"
        elif mode_state.applications_stage == "OPEN_SEEN":
            mode_state.applications_stage = "IDLE"
            mode_state.last_applications_at = now
            if window.open_applications_page():
                return "Both hands close-open-close: opened macOS applications page"
            if window.supported:
                return "Both hands close-open-close: applications gesture"
            return "Applications preview only: Launchpad unavailable"
    elif pose == "OPEN":
        if mode_state.applications_stage == "CLOSED_SEEN":
            mode_state.applications_stage = "OPEN_SEEN"
        elif mode_state.applications_stage != "OPEN_SEEN":
            mode_state.applications_stage = "IDLE"
    else:
        if mode_state.applications_stage != "OPEN_SEEN":
            mode_state.applications_stage = "IDLE"

    return None


def process_window_mode_gesture(
    result: DetectionResult,
    window: WindowController,
    mode_state: ModeState,
) -> WindowStatus:
    if not mode_state.is_window_mode():
        return WindowStatus(False, "IDLE", mode_state.last_mode_message)

    message = process_window_switch_gesture(result, window, mode_state)
    if message is not None:
        direction = "ACTIVE"
        if "moved right" in message:
            direction = "RIGHT"
        elif "moved left" in message:
            direction = "LEFT"
        return WindowStatus(True, direction, message)

    return WindowStatus(True, "READY", "Window mode: use the right-hand window gesture")


def process_keyboard_gesture(
    result: DetectionResult,
    keyboard: KeyboardController,
    mode_state: ModeState,
    pinch_blocked: bool = False,
) -> KeyboardStatus:
    if not mode_state.is_keyboard_mode():
        return KeyboardStatus(False, None, "IDLE", mode_state.last_mode_message)

    active_idx = right_hand_index(result)
    if active_idx is None:
        mode_state.right_hand_pinch_active = False
        return KeyboardStatus(False, None, "IDLE", "Keyboard mode active: right hand only")

    right_hand = result.hand_landmarks[active_idx]
    pinch_active = is_pinch(right_hand)
    now = time.time()

    if pinch_blocked:
        mode_state.right_hand_pinch_active = False
        return KeyboardStatus(False, "space", "UI", "Pinch a mode button to switch modes")

    if pinch_active:
        if not mode_state.right_hand_pinch_active:
            mode_state.right_hand_pinch_active = True
            if now - mode_state.last_right_hand_pinch_at <= DOUBLE_PINCH_INTERVAL:
                pressed = False
                if now - mode_state.last_key_press_at >= KEY_PRESS_COOLDOWN:
                    pressed = keyboard.press("space")
                    if pressed:
                        mode_state.last_key_press_at = now
                mode_state.last_right_hand_pinch_at = 0.0
                if pressed:
                    return KeyboardStatus(True, "space", "DOUBLE PINCH", "Keyboard mode active: sent space")
                if keyboard.supported:
                    return KeyboardStatus(True, "space", "DOUBLE PINCH", "Keyboard mode active: space gesture detected")
                return KeyboardStatus(True, "space", "DOUBLE PINCH", "Keyboard preview only: key press unavailable")
            mode_state.last_right_hand_pinch_at = now
    else:
        mode_state.right_hand_pinch_active = False

    return KeyboardStatus(False, "space", "DOUBLE PINCH", "Keyboard mode active: double pinch with right hand for space")


def canvas_to_screen(x: int, y: int, mouse: MouseController) -> Tuple[int, int]:
    screen_x = int(np.clip(x / FRAME_WIDTH, 0.0, 1.0) * mouse.screen_width)
    screen_y = int(np.clip(y / FRAME_HEIGHT, 0.0, 1.0) * mouse.screen_height)
    return screen_x, screen_y


def process_mouse_gesture(
    result: DetectionResult,
    mouse: MouseController,
    mode_state: ModeState,
    pinch_blocked: bool = False,
) -> MouseStatus:
    if not mode_state.is_mouse_mode():
        return MouseStatus(False, mouse.dragging, mode_state.last_mode_message, mouse.cursor_x, mouse.cursor_y)

    if not result.hand_landmarks:
        if mouse.dragging:
            mouse.mouse_up()
        mode_state.mouse_pinch_active = False
        mode_state.mouse_right_click_fired = False
        mode_state.mouse_zoom_active = False
        mode_state.mouse_zoom_anchor_distance = 0.0
        return MouseStatus(False, mouse.dragging, "Mouse touch mode: show your right hand to control cursor", mouse.cursor_x, mouse.cursor_y)

    active_idx = right_hand_index(result)
    if active_idx is None:
        if mouse.dragging:
            mouse.mouse_up()
        mode_state.mouse_pinch_active = False
        mode_state.mouse_right_click_fired = False
        mode_state.mouse_zoom_active = False
        mode_state.mouse_zoom_anchor_distance = 0.0
        return MouseStatus(False, mouse.dragging, "Mouse touch mode: right hand only", mouse.cursor_x, mouse.cursor_y)

    primary_hand = result.hand_landmarks[active_idx]
    tip_x, tip_y = fingertip_position(primary_hand)
    screen_x, screen_y = canvas_to_screen(tip_x, tip_y, mouse)
    zoom_active = is_two_finger_zoom(primary_hand)
    pointer_active = is_pointer(primary_hand)
    pinch_active = is_pinch(primary_hand)
    now = time.time()

    if pinch_blocked:
        if mouse.dragging:
            mouse.mouse_up()
        mode_state.mouse_pinch_active = False
        mode_state.mouse_right_click_fired = False
        mode_state.mouse_zoom_active = False
        mode_state.mouse_zoom_anchor_distance = 0.0
        return MouseStatus(True, mouse.dragging, "Pinch a mode button to switch modes", mouse.cursor_x, mouse.cursor_y)

    if zoom_active:
        if mouse.dragging:
            mouse.mouse_up()
        mode_state.mouse_pinch_active = False
        mode_state.mouse_right_click_fired = False

        current_distance = two_finger_zoom_distance(primary_hand)
        if not mode_state.mouse_zoom_active:
            mode_state.mouse_zoom_active = True
            mode_state.mouse_zoom_anchor_distance = current_distance
            return MouseStatus(True, mouse.dragging, "Mouse touch mode: spread/close two fingers to zoom", mouse.cursor_x, mouse.cursor_y)

        distance_delta = current_distance - mode_state.mouse_zoom_anchor_distance
        if now - mode_state.last_zoom_at >= ZOOM_COOLDOWN and distance_delta >= ZOOM_DISTANCE_THRESHOLD:
            mode_state.mouse_zoom_anchor_distance = current_distance
            mode_state.last_zoom_at = now
            if mouse.zoom_in():
                return MouseStatus(True, mouse.dragging, "Mouse touch mode: zoom in", mouse.cursor_x, mouse.cursor_y)
            return MouseStatus(True, mouse.dragging, "Mouse preview only: zoom unavailable", mouse.cursor_x, mouse.cursor_y)
        if now - mode_state.last_zoom_at >= ZOOM_COOLDOWN and distance_delta <= -ZOOM_DISTANCE_THRESHOLD:
            mode_state.mouse_zoom_anchor_distance = current_distance
            mode_state.last_zoom_at = now
            if mouse.zoom_out():
                return MouseStatus(True, mouse.dragging, "Mouse touch mode: zoom out", mouse.cursor_x, mouse.cursor_y)
            return MouseStatus(True, mouse.dragging, "Mouse preview only: zoom unavailable", mouse.cursor_x, mouse.cursor_y)

        return MouseStatus(True, mouse.dragging, "Mouse touch mode: spread/close two fingers to zoom", mouse.cursor_x, mouse.cursor_y)

    mode_state.mouse_zoom_active = False
    mode_state.mouse_zoom_anchor_distance = 0.0

    moved = False
    if pointer_active or pinch_active or mouse.dragging:
        moved = mouse.move(screen_x, screen_y)

    if pinch_active:
        if not mode_state.mouse_pinch_active:
            mode_state.mouse_pinch_active = True
            mode_state.mouse_pinch_started_at = now
            mode_state.mouse_pinch_anchor_x = mouse.cursor_x
            mode_state.mouse_pinch_anchor_y = mouse.cursor_y
            mode_state.mouse_right_click_fired = False
        moved_distance = math.hypot(
            mouse.cursor_x - mode_state.mouse_pinch_anchor_x,
            mouse.cursor_y - mode_state.mouse_pinch_anchor_y,
        )
        hold_time = now - mode_state.mouse_pinch_started_at

        if not mouse.dragging and not mode_state.mouse_right_click_fired and moved_distance >= DRAG_START_THRESHOLD:
            mouse.mouse_down()
        elif not mouse.dragging and not mode_state.mouse_right_click_fired and hold_time >= RIGHT_CLICK_HOLD_SECONDS:
            if mouse.right_click():
                mode_state.mouse_right_click_fired = True
        if mouse.dragging:
            message = "Mouse touch mode: right-hand drag in progress"
        elif mode_state.mouse_right_click_fired:
            message = "Mouse touch mode: right click sent"
        else:
            remaining = max(0.0, RIGHT_CLICK_HOLD_SECONDS - hold_time)
            message = f"Mouse touch mode: hold pinch {remaining:.1f}s for right click"
    else:
        if mouse.dragging:
            mouse.mouse_up()
        mode_state.mouse_pinch_active = False
        mode_state.mouse_right_click_fired = False

    if not mouse.supported:
        message = "Mouse preview only: cursor control unavailable"
    elif pointer_active and moved:
        message = "Mouse touch mode: move right index finger, pinch to drag and drop"
    elif not pointer_active and not pinch_active:
        message = "Mouse touch mode: show only the right index finger to move cursor"
    elif not pinch_active:
        message = "Mouse touch mode active"

    return MouseStatus(True, mouse.dragging, message, mouse.cursor_x, mouse.cursor_y)


def process_scroll_gesture(
    result: DetectionResult,
    volume: VolumeController,
    mouse: MouseController,
    mode_state: ModeState,
    pinch_blocked: bool = False,
) -> ScrollStatus:
    if not mode_state.is_scroll_mode():
        return ScrollStatus(False, "IDLE", mode_state.last_mode_message, volume.last_known_level)

    if mouse.dragging:
        mouse.mouse_up()
    mode_state.mouse_pinch_active = False
    mode_state.mouse_right_click_fired = False

    if pinch_blocked:
        return ScrollStatus(False, "UI", "Pinch a mode button to switch modes", volume.last_known_level)

    active_idx = right_hand_index(result)
    if active_idx is None:
        return ScrollStatus(False, "IDLE", "Scroll mode: right hand only", volume.last_known_level)

    primary_hand = result.hand_landmarks[active_idx]
    if not is_volume_gesture(primary_hand):
        return ScrollStatus(False, "IDLE", "Scroll mode: show right-hand thumb/index rotate gesture", volume.last_known_level)

    angle = thumb_index_angle(primary_hand)
    target_level = angle_to_level(angle)
    level = volume.get_level() if volume.supported else volume.last_known_level
    current_level = level
    now = time.time()

    if abs(target_level - current_level) >= 2 and now - mode_state.last_scroll_at >= SCROLL_COOLDOWN:
        changed = volume.set_level(target_level)
        mode_state.last_scroll_at = now
        level = volume.last_known_level
        if changed and target_level > current_level:
            message = "Scroll mode: volume up"
            direction = "VOLUME UP"
        elif changed and target_level < current_level:
            message = "Scroll mode: volume down"
            direction = "VOLUME DOWN"
        elif changed:
            message = f"Scroll mode: hold ({level}%)"
            direction = "HOLD"
        else:
            message = "Scroll preview only: macOS volume control unavailable"
            direction = "HOLD"
    else:
        level = target_level if volume.supported else level
        message = f"Scroll mode: hold ({target_level}%)"
        direction = "HOLD"

    if not volume.supported and direction == "HOLD":
        message = "Scroll preview only: macOS volume control unavailable"
    return ScrollStatus(True, direction, message, level)


def active_game_fruit_count(mode_state: ModeState) -> int:
    return sum(1 for fruit in mode_state.game_fruits if not fruit.cut and not fruit.is_bomb)


def active_game_bomb_count(mode_state: ModeState) -> int:
    return sum(1 for fruit in mode_state.game_fruits if not fruit.cut and fruit.is_bomb)


def active_game_target_count(mode_state: ModeState) -> int:
    return sum(1 for fruit in mode_state.game_fruits if not fruit.cut)


def spawn_game_fruit(mode_state: ModeState) -> None:
    is_bomb = random.random() < GAME_BOMB_CHANCE
    if is_bomb:
        name = "BOMB"
        color = (34, 34, 38)
        radius = random.randint(25, 34)
    else:
        name, color = random.choice(FRUIT_TYPES)
        radius = random.randint(24, 36)
    x = random.uniform(radius + 28, FRAME_WIDTH - radius - 28)
    y = FRAME_HEIGHT + radius
    vx = random.uniform(-170.0, 170.0)
    if x < FRAME_WIDTH * 0.28:
        vx = abs(vx) + random.uniform(30.0, 90.0)
    elif x > FRAME_WIDTH * 0.72:
        vx = -abs(vx) - random.uniform(30.0, 90.0)
    vy = random.uniform(-780.0, -540.0)

    mode_state.game_fruits.append(
        GameFruit(
            fruit_id=mode_state.game_next_fruit_id,
            name=name,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            radius=radius,
            color=color,
            is_bomb=is_bomb,
        )
    )
    mode_state.game_next_fruit_id += 1


def update_game_fruits(mode_state: ModeState, now: float) -> float:
    if mode_state.game_last_update_at <= 0.0:
        dt = 1.0 / 30.0
    else:
        dt = max(0.0, min(now - mode_state.game_last_update_at, 0.05))
    mode_state.game_last_update_at = now

    if (
        active_game_target_count(mode_state) < GAME_MAX_FRUITS
        and now - mode_state.game_last_spawn_at >= GAME_SPAWN_INTERVAL
    ):
        spawn_game_fruit(mode_state)
        mode_state.game_last_spawn_at = now

    kept_fruits = []
    for fruit in mode_state.game_fruits:
        fruit.vy += GAME_GRAVITY * dt
        fruit.x += fruit.vx * dt
        fruit.y += fruit.vy * dt

        if fruit.cut:
            lifetime = GAME_BOMB_BLAST_LIFETIME if fruit.is_bomb else GAME_CUT_LIFETIME
            if now - fruit.cut_at <= lifetime:
                kept_fruits.append(fruit)
            continue

        off_left = fruit.x + fruit.radius < -GAME_FRUIT_OFFSCREEN_MARGIN
        off_right = fruit.x - fruit.radius > FRAME_WIDTH + GAME_FRUIT_OFFSCREEN_MARGIN
        off_bottom = fruit.y - fruit.radius > FRAME_HEIGHT + GAME_FRUIT_OFFSCREEN_MARGIN
        if not off_left and not off_right and not off_bottom:
            kept_fruits.append(fruit)

    mode_state.game_fruits = kept_fruits
    return dt


def normalized_vector(dx: float, dy: float, fallback_dx: float, fallback_dy: float) -> Tuple[float, float]:
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return fallback_dx, fallback_dy
    return dx / length, dy / length


def game_aim_from_hand(hand_landmarks, mode_state: ModeState) -> Tuple[float, float]:
    base = hand_landmarks[5]
    tip = hand_landmarks[8]
    dx = (tip.x - base.x) * FRAME_WIDTH
    dy = (tip.y - base.y) * FRAME_HEIGHT
    return normalized_vector(dx, dy, mode_state.game_aim_dx, mode_state.game_aim_dy)


def game_muzzle_position(pointer_x: int, pointer_y: int, aim_dx: float, aim_dy: float) -> Tuple[float, float]:
    return (
        pointer_x + aim_dx * GAME_GUN_MUZZLE_DISTANCE,
        pointer_y + aim_dy * GAME_GUN_MUZZLE_DISTANCE,
    )


def game_thumb_triggered(mode_state: ModeState, hand_landmarks, pointer_x: int, pointer_y: int) -> bool:
    thumb_x, thumb_y = thumb_position(hand_landmarks)
    current_relative = (thumb_x - pointer_x, thumb_y - pointer_y)
    previous_relative = mode_state.game_previous_thumb_relative
    mode_state.game_previous_thumb_relative = current_relative
    if previous_relative is None:
        return False

    thumb_move = math.hypot(
        current_relative[0] - previous_relative[0],
        current_relative[1] - previous_relative[1],
    )
    return thumb_move >= GAME_THUMB_TRIGGER_MOVE_THRESHOLD


def spawn_game_bullet(
    mode_state: ModeState,
    pointer_x: int,
    pointer_y: int,
    aim_dx: float,
    aim_dy: float,
    now: float,
) -> bool:
    if now - mode_state.game_last_bullet_at < GAME_BULLET_FIRE_INTERVAL:
        return False

    muzzle_x, muzzle_y = game_muzzle_position(pointer_x, pointer_y, aim_dx, aim_dy)
    mode_state.game_bullets.append(
        GameBullet(
            bullet_id=mode_state.game_next_bullet_id,
            x=muzzle_x,
            y=muzzle_y,
            vx=aim_dx * GAME_BULLET_SPEED,
            vy=aim_dy * GAME_BULLET_SPEED,
            created_at=now,
        )
    )
    mode_state.game_next_bullet_id += 1
    mode_state.game_last_bullet_at = now
    return True


def update_game_bullets(mode_state: ModeState, dt: float, now: float) -> None:
    kept_bullets = []
    for bullet in mode_state.game_bullets:
        bullet.x += bullet.vx * dt
        bullet.y += bullet.vy * dt

        offscreen = (
            bullet.x < -40
            or bullet.x > FRAME_WIDTH + 40
            or bullet.y < -40
            or bullet.y > FRAME_HEIGHT + 40
        )
        expired = now - bullet.created_at > GAME_BULLET_LIFETIME
        if not offscreen and not expired:
            kept_bullets.append(bullet)
    mode_state.game_bullets = kept_bullets


def apply_game_bullet_hits(mode_state: ModeState, now: float) -> Tuple[int, int]:
    fruit_hit_count = 0
    bomb_hit_count = 0
    remaining_bullets = []

    for bullet in mode_state.game_bullets:
        hit_target = False
        bullet_speed = math.hypot(bullet.vx, bullet.vy)
        if bullet_speed <= 1.0:
            split_dx = 1.0
            split_dy = 0.0
        else:
            split_dx = -bullet.vy / bullet_speed
            split_dy = bullet.vx / bullet_speed

        for fruit in mode_state.game_fruits:
            if fruit.cut:
                continue
            if math.hypot(fruit.x - bullet.x, fruit.y - bullet.y) <= fruit.radius + GAME_BULLET_RADIUS:
                fruit.cut = True
                fruit.cut_at = now
                fruit.split_dx = split_dx
                fruit.split_dy = split_dy
                fruit.vx *= 0.35
                fruit.vy *= 0.35
                hit_target = True
                if fruit.is_bomb:
                    bomb_hit_count += 1
                else:
                    fruit_hit_count += 1
                break

        if not hit_target:
            remaining_bullets.append(bullet)

    if bomb_hit_count > 0:
        mode_state.game_score = 0
    elif fruit_hit_count > 0:
        mode_state.game_score += fruit_hit_count
    mode_state.game_bullets = remaining_bullets
    return fruit_hit_count, bomb_hit_count


def process_game_gesture(
    result: DetectionResult,
    mouse: MouseController,
    mode_state: ModeState,
) -> GameStatus:
    if not mode_state.is_game_mode():
        return GameStatus(
            False,
            False,
            mode_state.last_mode_message,
            0,
            0,
            mode_state.game_aim_dx,
            mode_state.game_aim_dy,
            mode_state.game_score,
            0,
            0,
            0,
            False,
        )

    if mouse.dragging:
        mouse.mouse_up()
    mode_state.mouse_pinch_active = False
    mode_state.mouse_right_click_fired = False
    mode_state.mouse_zoom_active = False
    mode_state.mouse_zoom_anchor_distance = 0.0

    now = time.time()
    dt = update_game_fruits(mode_state, now)

    active_idx = right_hand_index(result)
    pointer_active = False
    pointer_x = 0
    pointer_y = 0
    aim_dx = mode_state.game_aim_dx
    aim_dy = mode_state.game_aim_dy
    fired = False
    if active_idx is not None:
        primary_hand = result.hand_landmarks[active_idx]
        pointer_x, pointer_y = fingertip_position(primary_hand)
        aim_dx, aim_dy = game_aim_from_hand(primary_hand, mode_state)
        mode_state.game_aim_dx = aim_dx
        mode_state.game_aim_dy = aim_dy
        pointer_active = is_pointer(primary_hand)
        if pointer_active:
            if game_thumb_triggered(mode_state, primary_hand, pointer_x, pointer_y):
                fired = spawn_game_bullet(mode_state, pointer_x, pointer_y, aim_dx, aim_dy, now)
        else:
            mode_state.game_previous_thumb_relative = None
    else:
        mode_state.game_previous_thumb_relative = None

    update_game_bullets(mode_state, dt, now)
    fruit_hit_count, bomb_hit_count = apply_game_bullet_hits(mode_state, now)

    if active_idx is None:
        if bomb_hit_count > 0:
            message = "Game mode: bomb hit! Score reset"
        elif fruit_hit_count == 1:
            message = "Game mode: bullet hit 1 fruit"
        elif fruit_hit_count > 1:
            message = f"Game mode: bullets hit {fruit_hit_count} fruits"
        else:
            message = "Game mode: show your right hand to control the gun"
        return GameStatus(
            True,
            False,
            message,
            0,
            0,
            aim_dx,
            aim_dy,
            mode_state.game_score,
            active_game_fruit_count(mode_state),
            fruit_hit_count,
            active_game_bomb_count(mode_state),
            bomb_hit_count > 0,
        )

    if pointer_active:
        if bomb_hit_count > 0:
            message = "Game mode: bomb hit! Score reset"
        elif fruit_hit_count == 1:
            message = "Game mode: bullet hit 1 fruit"
        elif fruit_hit_count > 1:
            message = f"Game mode: bullets hit {fruit_hit_count} fruits"
        elif fired:
            message = "Game mode: shot fired"
        else:
            message = "Game mode: move thumb to fire"
        return GameStatus(
            True,
            True,
            message,
            pointer_x,
            pointer_y,
            aim_dx,
            aim_dy,
            mode_state.game_score,
            active_game_fruit_count(mode_state),
            fruit_hit_count,
            active_game_bomb_count(mode_state),
            bomb_hit_count > 0,
        )

    if bomb_hit_count > 0:
        message = "Game mode: bomb hit! Score reset"
    elif fruit_hit_count == 1:
        message = "Game mode: bullet hit 1 fruit"
    elif fruit_hit_count > 1:
        message = f"Game mode: bullets hit {fruit_hit_count} fruits"
    else:
        message = "Game mode: point with your right index finger to control the gun"

    return GameStatus(
        True,
        False,
        message,
        pointer_x,
        pointer_y,
        aim_dx,
        aim_dy,
        mode_state.game_score,
        active_game_fruit_count(mode_state),
        fruit_hit_count,
        active_game_bomb_count(mode_state),
        bomb_hit_count > 0,
    )


def spawn_space_enemy(mode_state: ModeState) -> None:
    radius = random.randint(14, 24)
    enemy = SpaceEnemy(
        enemy_id=mode_state.space_next_enemy_id,
        x=FRAME_WIDTH + radius + random.randint(10, 90),
        y=random.randint(84, FRAME_HEIGHT - 68),
        vx=-random.uniform(SPACE_ENEMY_SPEED_MIN, SPACE_ENEMY_SPEED_MAX),
        radius=radius,
    )
    mode_state.space_enemies.append(enemy)
    mode_state.space_next_enemy_id += 1


def spawn_space_ammo(mode_state: ModeState) -> None:
    ammo = SpaceAmmo(
        ammo_id=mode_state.space_next_ammo_id,
        x=FRAME_WIDTH + SPACE_AMMO_RADIUS + random.randint(20, 130),
        y=random.randint(94, FRAME_HEIGHT - 76),
        vx=-random.uniform(120.0, 190.0),
        radius=SPACE_AMMO_RADIUS,
    )
    mode_state.space_ammo_packs.append(ammo)
    mode_state.space_next_ammo_id += 1


def fire_space_bullet(mode_state: ModeState, now: float) -> bool:
    if now - mode_state.space_last_fire_at < SPACE_BULLET_FIRE_INTERVAL:
        return False
    if mode_state.space_ammo <= 0:
        return False
    mode_state.space_bullets.append(
        SpaceBullet(
            bullet_id=mode_state.space_next_bullet_id,
            x=mode_state.space_ship_x + SPACE_SHIP_RADIUS + 6,
            y=mode_state.space_ship_y,
            vx=SPACE_BULLET_SPEED,
        )
    )
    mode_state.space_next_bullet_id += 1
    mode_state.space_ammo -= 1
    mode_state.space_last_fire_at = now
    return True


def reset_space_round(mode_state: ModeState) -> None:
    mode_state.space_score = 0
    mode_state.space_lives = SPACE_STARTING_LIVES
    mode_state.space_ammo = SPACE_STARTING_AMMO
    mode_state.space_bullets = []
    mode_state.space_enemies = []
    mode_state.space_ammo_packs = []
    mode_state.space_ship_x = 120.0
    mode_state.space_ship_y = FRAME_HEIGHT / 2
    mode_state.space_last_spawn_at = 0.0
    mode_state.space_last_ammo_spawn_at = 0.0
    mode_state.space_last_fire_at = 0.0
    mode_state.space_last_hit_at = time.time()


def update_space_world(mode_state: ModeState, now: float) -> Tuple[int, bool, bool, bool]:
    if mode_state.space_last_update_at <= 0.0:
        dt = 1.0 / 30.0
    else:
        dt = max(0.0, min(now - mode_state.space_last_update_at, 0.05))
    mode_state.space_last_update_at = now

    if len(mode_state.space_enemies) < SPACE_MAX_ENEMIES and now - mode_state.space_last_spawn_at >= SPACE_ENEMY_SPAWN_INTERVAL:
        spawn_space_enemy(mode_state)
        mode_state.space_last_spawn_at = now

    if (
        mode_state.space_ammo < SPACE_MAX_AMMO
        and len(mode_state.space_ammo_packs) < SPACE_MAX_AMMO_PACKS
        and now - mode_state.space_last_ammo_spawn_at >= SPACE_AMMO_SPAWN_INTERVAL
    ):
        spawn_space_ammo(mode_state)
        mode_state.space_last_ammo_spawn_at = now

    kept_bullets = []
    for bullet in mode_state.space_bullets:
        bullet.x += bullet.vx * dt
        if bullet.x <= FRAME_WIDTH + 28:
            kept_bullets.append(bullet)
    mode_state.space_bullets = kept_bullets

    kept_enemies = []
    for enemy in mode_state.space_enemies:
        enemy.x += enemy.vx * dt
        if enemy.x + enemy.radius >= -40:
            kept_enemies.append(enemy)
    mode_state.space_enemies = kept_enemies

    kept_ammo_packs = []
    for ammo in mode_state.space_ammo_packs:
        ammo.x += ammo.vx * dt
        if ammo.x + ammo.radius >= -40:
            kept_ammo_packs.append(ammo)
    mode_state.space_ammo_packs = kept_ammo_packs

    hit_count = 0
    remaining_bullets = []
    hit_enemy_ids = set()
    for bullet in mode_state.space_bullets:
        bullet_hit = False
        for enemy in mode_state.space_enemies:
            if enemy.enemy_id in hit_enemy_ids:
                continue
            if math.hypot(enemy.x - bullet.x, enemy.y - bullet.y) <= enemy.radius + 6:
                hit_enemy_ids.add(enemy.enemy_id)
                hit_count += 1
                bullet_hit = True
                break
        if not bullet_hit:
            remaining_bullets.append(bullet)
    if hit_count > 0:
        mode_state.space_score += hit_count * 10
    mode_state.space_bullets = remaining_bullets
    mode_state.space_enemies = [
        enemy for enemy in mode_state.space_enemies if enemy.enemy_id not in hit_enemy_ids
    ]

    damaged = False
    if now - mode_state.space_last_hit_at >= SPACE_HIT_COOLDOWN:
        remaining_enemies = []
        for enemy in mode_state.space_enemies:
            ship_distance = math.hypot(enemy.x - mode_state.space_ship_x, enemy.y - mode_state.space_ship_y)
            if not damaged and ship_distance <= enemy.radius + SPACE_SHIP_RADIUS:
                damaged = True
                mode_state.space_lives -= 1
                mode_state.space_last_hit_at = now
            else:
                remaining_enemies.append(enemy)
        mode_state.space_enemies = remaining_enemies

    picked_ammo = False
    remaining_ammo_packs = []
    for ammo in mode_state.space_ammo_packs:
        pickup_distance = math.hypot(ammo.x - mode_state.space_ship_x, ammo.y - mode_state.space_ship_y)
        if pickup_distance <= ammo.radius + SPACE_SHIP_RADIUS:
            picked_ammo = True
            mode_state.space_ammo = SPACE_MAX_AMMO
        else:
            remaining_ammo_packs.append(ammo)
    mode_state.space_ammo_packs = remaining_ammo_packs

    reset = False
    if mode_state.space_lives <= 0:
        reset_space_round(mode_state)
        reset = True

    return hit_count, damaged, reset, picked_ammo


def process_space_game_gesture(
    result: DetectionResult,
    mouse: MouseController,
    mode_state: ModeState,
) -> SpaceGameStatus:
    if not mode_state.is_space_game_mode():
        return SpaceGameStatus(
            False,
            False,
            mode_state.last_mode_message,
            mode_state.space_score,
            mode_state.space_lives,
            mode_state.space_ammo,
            len(mode_state.space_enemies),
            len(mode_state.space_ammo_packs),
        )

    if mouse.dragging:
        mouse.mouse_up()
    mode_state.mouse_pinch_active = False
    mode_state.mouse_right_click_fired = False
    mode_state.mouse_zoom_active = False
    mode_state.mouse_zoom_anchor_distance = 0.0

    now = time.time()
    hand_active = False
    shooting = False
    fired = False
    active_idx = right_hand_index(result)
    if active_idx is not None:
        primary_hand = result.hand_landmarks[active_idx]
        hand_active = is_open_hand_relaxed(primary_hand)
        shooting = is_closed_hand(primary_hand)
        if hand_active or shooting:
            target_x, target_y = hand_center_position(primary_hand)
            target_x = int(np.clip(target_x, 60, FRAME_WIDTH * 0.42))
            target_y = int(np.clip(target_y, 74, FRAME_HEIGHT - 54))
            mode_state.space_ship_x = (0.72 * mode_state.space_ship_x) + (0.28 * target_x)
            mode_state.space_ship_y = (0.72 * mode_state.space_ship_y) + (0.28 * target_y)
        if shooting:
            fired = fire_space_bullet(mode_state, now)

    hit_count, damaged, reset, picked_ammo = update_space_world(mode_state, now)

    if reset:
        message = "Space game: ship destroyed, score reset"
    elif picked_ammo:
        message = "Space game: ammo refilled"
    elif damaged:
        message = "Space game: ship hit"
    elif hit_count == 1:
        message = "Space game: enemy down"
    elif hit_count > 1:
        message = f"Space game: {hit_count} enemies down"
    elif fired:
        message = "Space game: shot fired"
    elif shooting and mode_state.space_ammo <= 0:
        message = "Space game: out of ammo, collect ammo"
    elif shooting:
        message = "Space game: fist flying and shooting"
    elif hand_active:
        message = "Space game: open hand flying"
    else:
        message = "Space game: open hand to fly, close fist to shoot"

    return SpaceGameStatus(
        True,
        hand_active or shooting,
        message,
        mode_state.space_score,
        mode_state.space_lives,
        mode_state.space_ammo,
        len(mode_state.space_enemies),
        len(mode_state.space_ammo_packs),
    )


def snake_direction_name(direction: Tuple[int, int]) -> str:
    if direction == (0, -1):
        return "UP"
    if direction == (0, 1):
        return "DOWN"
    if direction == (-1, 0):
        return "LEFT"
    return "RIGHT"


def snake_level_for_score(score: int) -> int:
    return min(SNAKE_MAX_LEVEL, 1 + (score // SNAKE_LEVEL_SCORE_STEP))


def snake_move_interval(level: int) -> float:
    return max(SNAKE_MOVE_INTERVAL_MIN, SNAKE_MOVE_INTERVAL_START - ((level - 1) * 0.022))


def build_snake_obstacles(level: int) -> List[Tuple[int, int]]:
    cells = set()

    def add_cell(x: int, y: int) -> None:
        if 0 <= x < SNAKE_COLS and 0 <= y < SNAKE_ROWS:
            cells.add((x, y))

    if level >= 2:
        for x in range(5, 13):
            add_cell(x, 5)
        for x in range(19, 27):
            add_cell(x, SNAKE_ROWS - 6)

    if level >= 3:
        for y in range(7, 15):
            add_cell(7, y)
            add_cell(SNAKE_COLS - 8, y)

    if level >= 4:
        for x in range(3, 8):
            add_cell(x, 3)
            add_cell(x, SNAKE_ROWS - 4)
            add_cell(SNAKE_COLS - x - 1, 3)
            add_cell(SNAKE_COLS - x - 1, SNAKE_ROWS - 4)

    if level >= 5:
        for x in range(12, 20):
            if x not in (15, 16):
                add_cell(x, 8)
                add_cell(x, 14)
        for y in range(9, 14):
            if y != 11:
                add_cell(12, y)
                add_cell(19, y)

    if level >= 6:
        for x in range(4, SNAKE_COLS - 4, 4):
            add_cell(x, 10)
            add_cell(x + 1, 10)
            add_cell(x + 2, 11)

    return sorted(cells)


def spawn_snake_food(mode_state: ModeState) -> None:
    blocked = set(mode_state.snake_cells)
    blocked.update(mode_state.snake_obstacles)
    choices = [
        (x, y)
        for y in range(SNAKE_ROWS)
        for x in range(SNAKE_COLS)
        if (x, y) not in blocked
    ]
    if choices:
        mode_state.snake_food = random.choice(choices)


def reset_snake_game(mode_state: ModeState) -> None:
    center_x = SNAKE_COLS // 2
    center_y = SNAKE_ROWS // 2
    mode_state.snake_cells = [(center_x - offset, center_y) for offset in range(SNAKE_START_LENGTH)]
    mode_state.snake_direction = (1, 0)
    mode_state.snake_next_direction = (1, 0)
    mode_state.snake_score = 0
    mode_state.snake_level = 1
    mode_state.snake_obstacles = build_snake_obstacles(mode_state.snake_level)
    mode_state.snake_game_over = False
    mode_state.snake_game_over_at = 0.0
    mode_state.snake_last_step_at = time.time()
    spawn_snake_food(mode_state)


def snake_thumb_direction(hand_landmarks) -> Optional[Tuple[int, int]]:
    thumb_base = hand_landmarks[2]
    thumb_tip = hand_landmarks[4]
    dx = (thumb_tip.x - thumb_base.x) * FRAME_WIDTH
    dy = (thumb_tip.y - thumb_base.y) * FRAME_HEIGHT
    if max(abs(dx), abs(dy)) < SNAKE_THUMB_DIRECTION_THRESHOLD:
        return None
    if abs(dx) >= abs(dy):
        return (1, 0) if dx > 0 else (-1, 0)
    return (0, 1) if dy > 0 else (0, -1)


def set_snake_next_direction(mode_state: ModeState, direction: Tuple[int, int]) -> bool:
    if (
        direction[0] == -mode_state.snake_direction[0]
        and direction[1] == -mode_state.snake_direction[1]
    ):
        return False
    mode_state.snake_next_direction = direction
    return True


def update_snake_level(mode_state: ModeState) -> bool:
    next_level = snake_level_for_score(mode_state.snake_score)
    if next_level == mode_state.snake_level:
        return False

    mode_state.snake_level = next_level
    blocked = set(mode_state.snake_cells)
    blocked.add(mode_state.snake_food)
    mode_state.snake_obstacles = [
        cell for cell in build_snake_obstacles(next_level) if cell not in blocked
    ]
    return True


def step_snake_game(mode_state: ModeState, now: float) -> str:
    if not mode_state.snake_cells:
        reset_snake_game(mode_state)

    mode_state.snake_direction = mode_state.snake_next_direction
    head_x, head_y = mode_state.snake_cells[0]
    next_head = (
        head_x + mode_state.snake_direction[0],
        head_y + mode_state.snake_direction[1],
    )
    ate_food = next_head == mode_state.snake_food
    body_collision_cells = mode_state.snake_cells if ate_food else mode_state.snake_cells[:-1]

    hit_wall = (
        next_head[0] < 0
        or next_head[0] >= SNAKE_COLS
        or next_head[1] < 0
        or next_head[1] >= SNAKE_ROWS
    )
    hit_body = next_head in body_collision_cells
    hit_obstacle = next_head in mode_state.snake_obstacles
    if hit_wall or hit_body or hit_obstacle:
        mode_state.snake_game_over = True
        mode_state.snake_game_over_at = now
        return "crashed"

    mode_state.snake_cells.insert(0, next_head)
    if ate_food:
        mode_state.snake_score += 1
        level_changed = update_snake_level(mode_state)
        spawn_snake_food(mode_state)
        return "level" if level_changed else "food"

    mode_state.snake_cells.pop()
    return "move"


def process_snake_game_gesture(
    result: DetectionResult,
    mouse: MouseController,
    mode_state: ModeState,
) -> SnakeGameStatus:
    if not mode_state.is_snake_game_mode():
        return SnakeGameStatus(
            False,
            False,
            mode_state.last_mode_message,
            mode_state.snake_score,
            mode_state.snake_level,
            len(mode_state.snake_cells),
            snake_direction_name(mode_state.snake_direction),
            mode_state.snake_game_over,
        )

    if mouse.dragging:
        mouse.mouse_up()
    mode_state.mouse_pinch_active = False
    mode_state.mouse_right_click_fired = False
    mode_state.mouse_zoom_active = False
    mode_state.mouse_zoom_anchor_distance = 0.0

    if not mode_state.snake_cells:
        reset_snake_game(mode_state)

    now = time.time()
    hand_active = False
    requested_direction = None
    active_idx = right_hand_index(result)
    if active_idx is not None:
        hand_active = True
        requested_direction = snake_thumb_direction(result.hand_landmarks[active_idx])
        if requested_direction is not None:
            set_snake_next_direction(mode_state, requested_direction)

    step_result = "idle"
    if mode_state.snake_game_over:
        if requested_direction is not None and now - mode_state.snake_game_over_at >= 0.7:
            reset_snake_game(mode_state)
            set_snake_next_direction(mode_state, requested_direction)
            step_result = "restart"
    elif now - mode_state.snake_last_step_at >= snake_move_interval(mode_state.snake_level):
        step_result = step_snake_game(mode_state, now)
        mode_state.snake_last_step_at = now

    if mode_state.snake_game_over:
        message = "Snake game: crashed, point thumb to restart"
    elif step_result == "restart":
        message = "Snake game: restarted"
    elif step_result == "level":
        message = f"Snake game: level {mode_state.snake_level}"
    elif step_result == "food":
        message = "Snake game: food eaten"
    elif requested_direction is None:
        message = "Snake game: point thumb up, down, left, or right"
    else:
        message = f"Snake game: thumb {snake_direction_name(mode_state.snake_next_direction)}"

    return SnakeGameStatus(
        True,
        hand_active,
        message,
        mode_state.snake_score,
        mode_state.snake_level,
        len(mode_state.snake_cells),
        snake_direction_name(mode_state.snake_direction),
        mode_state.snake_game_over,
    )


def scale_color(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(int(np.clip(channel * factor, 0, 255)) for channel in color)


def draw_game_bomb(frame: np.ndarray, bomb: GameFruit) -> None:
    center = (int(bomb.x), int(bomb.y))
    radius = bomb.radius
    cv2.circle(frame, center, radius + 3, (12, 12, 14), -1)
    cv2.circle(frame, center, radius, (36, 36, 42), -1)
    cv2.circle(frame, (center[0] - radius // 3, center[1] - radius // 3), max(4, radius // 5), (92, 92, 100), -1)
    fuse_start = (center[0] + radius // 3, center[1] - radius + 4)
    fuse_end = (center[0] + radius // 2, center[1] - radius - 15)
    cv2.line(frame, fuse_start, fuse_end, (80, 92, 120), 3)
    cv2.circle(frame, fuse_end, 5, (45, 220, 255), -1)
    cv2.line(frame, (fuse_end[0] - 7, fuse_end[1]), (fuse_end[0] + 7, fuse_end[1]), (45, 220, 255), 2)
    cv2.line(frame, (fuse_end[0], fuse_end[1] - 7), (fuse_end[0], fuse_end[1] + 7), (45, 220, 255), 2)


def draw_game_blast(frame: np.ndarray, bomb: GameFruit) -> None:
    age = max(0.0, time.time() - bomb.cut_at)
    progress = min(1.0, age / GAME_BOMB_BLAST_LIFETIME)
    center = (int(bomb.x), int(bomb.y))
    radius = int(bomb.radius + 55 * progress)
    inner_radius = max(8, int(radius * 0.45))
    outer_color = (0, 90, 255)
    mid_color = (0, 180, 255)
    inner_color = (230, 245, 255)

    for angle_deg in range(0, 360, 45):
        angle = math.radians(angle_deg)
        start = (
            int(center[0] + math.cos(angle) * inner_radius),
            int(center[1] + math.sin(angle) * inner_radius),
        )
        end = (
            int(center[0] + math.cos(angle) * (radius + 16)),
            int(center[1] + math.sin(angle) * (radius + 16)),
        )
        cv2.line(frame, start, end, mid_color, 3)

    cv2.circle(frame, center, radius, outer_color, -1)
    cv2.circle(frame, center, max(6, int(radius * 0.72)), mid_color, -1)
    cv2.circle(frame, center, max(4, int(radius * 0.38)), inner_color, -1)
    cv2.putText(frame, "BOOM", (center[0] - 42, center[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 36), 2)


def draw_whole_game_fruit(frame: np.ndarray, fruit: GameFruit) -> None:
    if fruit.is_bomb:
        draw_game_bomb(frame, fruit)
        return

    center = (int(fruit.x), int(fruit.y))
    radius = fruit.radius
    edge_color = scale_color(fruit.color, 0.55)
    highlight_color = scale_color(fruit.color, 1.35)

    cv2.circle(frame, center, radius + 3, edge_color, -1)
    cv2.circle(frame, center, radius, fruit.color, -1)
    cv2.circle(
        frame,
        (center[0] - radius // 3, center[1] - radius // 3),
        max(4, radius // 5),
        highlight_color,
        -1,
    )
    cv2.line(
        frame,
        (center[0] + radius // 8, center[1] - radius + 5),
        (center[0] + radius // 4, center[1] - radius - 8),
        (70, 105, 90),
        3,
    )
    cv2.ellipse(
        frame,
        (center[0] + radius // 2, center[1] - radius + 1),
        (max(7, radius // 3), max(4, radius // 6)),
        -30,
        0,
        360,
        (60, 175, 80),
        -1,
    )


def draw_cut_game_fruit(frame: np.ndarray, fruit: GameFruit) -> None:
    if fruit.is_bomb:
        draw_game_blast(frame, fruit)
        return

    age = max(0.0, time.time() - fruit.cut_at)
    spread = min(62.0, 12.0 + age * 85.0)
    radius = fruit.radius
    edge_color = scale_color(fruit.color, 0.52)
    pulp_color = scale_color(fruit.color, 1.45)
    seed_color = (45, 55, 70)

    left_center = (
        int(fruit.x - fruit.split_dx * spread),
        int(fruit.y - fruit.split_dy * spread),
    )
    right_center = (
        int(fruit.x + fruit.split_dx * spread),
        int(fruit.y + fruit.split_dy * spread),
    )

    cv2.ellipse(frame, left_center, (radius + 2, radius + 2), 0, 90, 270, edge_color, -1)
    cv2.ellipse(frame, left_center, (radius - 1, radius - 1), 0, 90, 270, fruit.color, -1)
    cv2.line(
        frame,
        (left_center[0], left_center[1] - radius + 2),
        (left_center[0], left_center[1] + radius - 2),
        pulp_color,
        4,
    )

    cv2.ellipse(frame, right_center, (radius + 2, radius + 2), 0, 270, 450, edge_color, -1)
    cv2.ellipse(frame, right_center, (radius - 1, radius - 1), 0, 270, 450, fruit.color, -1)
    cv2.line(
        frame,
        (right_center[0], right_center[1] - radius + 2),
        (right_center[0], right_center[1] + radius - 2),
        pulp_color,
        4,
    )

    for offset_y in (-radius // 3, 0, radius // 3):
        cv2.circle(frame, (left_center[0] + 4, left_center[1] + offset_y), 2, seed_color, -1)
        cv2.circle(frame, (right_center[0] - 4, right_center[1] + offset_y), 2, seed_color, -1)


def draw_game_bullets(frame: np.ndarray, mode_state: ModeState) -> None:
    for bullet in mode_state.game_bullets:
        bullet_speed = math.hypot(bullet.vx, bullet.vy)
        if bullet_speed <= 1.0:
            direction_x = 1.0
            direction_y = 0.0
        else:
            direction_x = bullet.vx / bullet_speed
            direction_y = bullet.vy / bullet_speed
        head = (int(bullet.x), int(bullet.y))
        tail = (
            int(bullet.x - direction_x * 22),
            int(bullet.y - direction_y * 22),
        )
        cv2.line(frame, tail, head, (35, 210, 255), 7)
        cv2.line(frame, tail, head, (230, 250, 255), 3)
        cv2.circle(frame, head, GAME_BULLET_RADIUS + 2, (30, 170, 255), -1)
        cv2.circle(frame, head, GAME_BULLET_RADIUS, (240, 255, 255), -1)


def draw_game_scene(frame: np.ndarray, mode_state: ModeState) -> None:
    for fruit in mode_state.game_fruits:
        if fruit.cut:
            draw_cut_game_fruit(frame, fruit)
        else:
            draw_whole_game_fruit(frame, fruit)
    draw_game_bullets(frame, mode_state)


def draw_keyboard_overlay(frame: np.ndarray, status: KeyboardStatus) -> None:
    panel_left = FRAME_WIDTH - 220
    panel_top = 80
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 140), (36, 40, 48), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 140), (120, 220, 255), 2)
    cv2.putText(frame, "KEYBOARD", (panel_left + 20, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, "Action: SPACE", (panel_left + 20, panel_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 220, 120), 2)
    cv2.putText(frame, status.direction, (panel_left + 20, panel_top + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 220, 255), 2)


def draw_mouse_overlay(frame: np.ndarray, status: MouseStatus, mouse: MouseController) -> None:
    panel_left = FRAME_WIDTH - 250
    panel_top = 80
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 176), (36, 40, 48), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 176), (120, 220, 255), 2)
    cv2.putText(frame, "MOUSE TOUCH", (panel_left + 20, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(frame, f"Drag: {'ON' if status.dragging else 'OFF'}", (panel_left + 20, panel_top + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 120), 2)
    cv2.putText(frame, f"X {mouse.cursor_x}", (panel_left + 20, panel_top + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 220, 255), 2)
    cv2.putText(frame, f"Y {mouse.cursor_y}", (panel_left + 120, panel_top + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 220, 255), 2)
    cv2.putText(frame, "Zoom: 2 fingers spread/close", (panel_left + 20, panel_top + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 255, 190), 1)


def draw_scroll_overlay(frame: np.ndarray, status: ScrollStatus) -> None:
    panel_left = FRAME_WIDTH - 240
    panel_top = 80
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 176), (36, 40, 48), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 176), (120, 220, 255), 2)
    cv2.putText(frame, "SCROLL", (panel_left + 20, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, "Action: VOLUME", (panel_left + 20, panel_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 220, 120), 2)
    cv2.putText(frame, status.direction, (panel_left + 20, panel_top + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 220, 255), 2)
    cv2.putText(frame, f"Level: {status.level}%", (panel_left + 20, panel_top + 146), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 255, 190), 2)
    bar_left = panel_left + 20
    bar_top = panel_top + 156
    bar_width = 180
    bar_height = 10
    filled_width = int((max(0, min(100, status.level)) / 100.0) * bar_width)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_left + bar_width, bar_top + bar_height), (64, 72, 84), -1)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_left + filled_width, bar_top + bar_height), (120, 255, 180), -1)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_left + bar_width, bar_top + bar_height), (120, 220, 255), 1)


def draw_window_overlay(frame: np.ndarray, status: WindowStatus) -> None:
    panel_left = FRAME_WIDTH - 260
    panel_top = 80
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 140), (36, 40, 48), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 140), (120, 220, 255), 2)
    cv2.putText(frame, "WINDOW SWITCH", (panel_left + 18, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(frame, "Action: SWAP", (panel_left + 20, panel_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 220, 120), 2)
    cv2.putText(frame, status.direction, (panel_left + 20, panel_top + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 220, 255), 2)


def game_local_point(x: int, y: int, aim_dx: float, aim_dy: float, forward: float, side: float) -> Tuple[int, int]:
    normal_x = -aim_dy
    normal_y = aim_dx
    return (
        int(x + aim_dx * forward + normal_x * side),
        int(y + aim_dy * forward + normal_y * side),
    )


def game_local_polygon(
    x: int,
    y: int,
    aim_dx: float,
    aim_dy: float,
    points: List[Tuple[float, float]],
) -> np.ndarray:
    return np.array(
        [game_local_point(x, y, aim_dx, aim_dy, forward, side) for forward, side in points],
        dtype=np.int32,
    )


def draw_game_gun(frame: np.ndarray, x: int, y: int, aim_dx: float, aim_dy: float) -> None:
    muzzle_x, muzzle_y = game_muzzle_position(x, y, aim_dx, aim_dy)
    muzzle = (int(muzzle_x), int(muzzle_y))
    barrel_start = game_local_point(x, y, aim_dx, aim_dy, 3, 0)
    shadow_start = game_local_point(x, y, aim_dx, aim_dy, 6, 4)
    shadow_end = game_local_point(x, y, aim_dx, aim_dy, GAME_GUN_MUZZLE_DISTANCE + 3, 4)
    body = game_local_polygon(
        x,
        y,
        aim_dx,
        aim_dy,
        [(-23, -2), (12, -10), (25, 6), (-13, 18)],
    )
    grip = game_local_polygon(
        x,
        y,
        aim_dx,
        aim_dy,
        [(-11, 14), (6, 19), (-6, 55), (-24, 49)],
    )
    trigger_guard = game_local_polygon(
        x,
        y,
        aim_dx,
        aim_dy,
        [(1, 16), (17, 17), (10, 31), (-2, 29)],
    )

    cv2.line(frame, shadow_start, shadow_end, (18, 22, 28), 13)
    cv2.line(frame, barrel_start, muzzle, (88, 94, 104), 13)
    cv2.line(frame, barrel_start, muzzle, (210, 220, 230), 4)
    cv2.circle(frame, muzzle, 7, (42, 46, 54), -1)
    cv2.fillConvexPoly(frame, body, (44, 55, 70))
    cv2.polylines(frame, [body], True, (180, 195, 210), 2)
    cv2.fillConvexPoly(frame, grip, (38, 76, 122))
    cv2.line(
        frame,
        game_local_point(x, y, aim_dx, aim_dy, -15, 24),
        game_local_point(x, y, aim_dx, aim_dy, -18, 48),
        (22, 42, 72),
        3,
    )
    cv2.polylines(frame, [trigger_guard], True, (190, 200, 210), 2)
    cv2.circle(frame, game_local_point(x, y, aim_dx, aim_dy, 1, 4), 4, (235, 210, 130), -1)


def draw_game_overlay(frame: np.ndarray, status: GameStatus) -> None:
    panel_left = FRAME_WIDTH - 240
    panel_top = 80
    border_color = (50, 80, 255) if status.bomb_hit else (120, 220, 255)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 198), (36, 40, 48), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 198), border_color, 2)
    cv2.putText(frame, "GAME", (panel_left + 20, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    state = "GUN READY" if status.pointer_active else "WAITING"
    cv2.putText(frame, state, (panel_left + 20, panel_top + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 120), 2)
    cv2.putText(frame, f"Score: {status.score}", (panel_left + 20, panel_top + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 220, 255), 2)
    cv2.putText(frame, f"Fruit: {status.fruit_count}", (panel_left + 20, panel_top + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 255, 190), 1)
    cv2.putText(frame, f"Bombs: {status.bomb_count}", (panel_left + 20, panel_top + 176), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 190, 150), 1)
    if status.pointer_active:
        draw_game_gun(frame, status.pointer_x, status.pointer_y, status.aim_dx, status.aim_dy)


def draw_space_stars(frame: np.ndarray) -> None:
    now = time.time()
    for idx in range(72):
        speed = 28 + (idx % 5) * 18
        x = int((idx * 137 - now * speed) % FRAME_WIDTH)
        y = (idx * 89 + 31) % FRAME_HEIGHT
        brightness = 90 + (idx % 4) * 38
        cv2.circle(frame, (x, y), 1 + (idx % 2), (brightness, brightness, brightness), -1)


def draw_space_ship(frame: np.ndarray, mode_state: ModeState) -> None:
    x = int(mode_state.space_ship_x)
    y = int(mode_state.space_ship_y)
    ship = np.array(
        [
            [x + 28, y],
            [x - 16, y - 16],
            [x - 8, y],
            [x - 16, y + 16],
        ],
        dtype=np.int32,
    )
    flame = np.array(
        [
            [x - 17, y - 8],
            [x - 34, y],
            [x - 17, y + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(frame, flame, (0, 120, 255))
    cv2.fillConvexPoly(frame, ship, (70, 235, 120))
    cv2.polylines(frame, [ship], True, (210, 255, 220), 2)
    cv2.circle(frame, (x + 3, y), 4, (255, 245, 120), -1)


def draw_space_enemy(frame: np.ndarray, enemy: SpaceEnemy) -> None:
    x = int(enemy.x)
    y = int(enemy.y)
    r = enemy.radius
    cv2.rectangle(frame, (x - r, y - r), (x + r, y + r), (40, 55, 180), -1)
    cv2.rectangle(frame, (x - r, y - r), (x + r, y + r), (80, 180, 255), 2)
    cv2.circle(frame, (x - r // 3, y - r // 5), max(2, r // 5), (230, 245, 255), -1)
    cv2.circle(frame, (x + r // 3, y - r // 5), max(2, r // 5), (230, 245, 255), -1)
    cv2.line(frame, (x - r, y + r), (x - r - 8, y + r + 8), (80, 180, 255), 2)
    cv2.line(frame, (x + r, y + r), (x + r + 8, y + r + 8), (80, 180, 255), 2)


def draw_space_ammo(frame: np.ndarray, ammo: SpaceAmmo) -> None:
    x = int(ammo.x)
    y = int(ammo.y)
    r = ammo.radius
    cv2.rectangle(frame, (x - r, y - r), (x + r, y + r), (30, 120, 80), -1)
    cv2.rectangle(frame, (x - r, y - r), (x + r, y + r), (120, 255, 180), 2)
    cv2.putText(frame, "A", (x - 7, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 255, 230), 2)


def draw_space_game_scene(frame: np.ndarray, mode_state: ModeState) -> None:
    frame[:] = (8, 10, 24)
    draw_space_stars(frame)
    for ammo in mode_state.space_ammo_packs:
        draw_space_ammo(frame, ammo)
    for bullet in mode_state.space_bullets:
        head = (int(bullet.x), int(bullet.y))
        tail = (int(bullet.x - 18), int(bullet.y))
        cv2.line(frame, tail, head, (60, 255, 255), 4)
        cv2.circle(frame, head, 4, (220, 255, 255), -1)
    for enemy in mode_state.space_enemies:
        draw_space_enemy(frame, enemy)
    draw_space_ship(frame, mode_state)


def draw_space_game_overlay(frame: np.ndarray, status: SpaceGameStatus) -> None:
    panel_left = FRAME_WIDTH - 250
    panel_top = 80
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 198), (22, 26, 40), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (FRAME_WIDTH - 20, panel_top + 198), (100, 240, 180), 2)
    cv2.putText(frame, "SPACE GAME", (panel_left + 18, panel_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    state = "HAND ACTIVE" if status.hand_active else "WAITING"
    cv2.putText(frame, state, (panel_left + 20, panel_top + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 120), 2)
    cv2.putText(frame, f"Score: {status.score}", (panel_left + 20, panel_top + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 220, 255), 2)
    cv2.putText(frame, f"Lives: {status.lives}", (panel_left + 20, panel_top + 140), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 255, 190), 1)
    cv2.putText(frame, f"Ammo: {status.ammo}", (panel_left + 20, panel_top + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 120), 1)


def snake_cell_rect(cell: Tuple[int, int], inset: int = 1) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    x, y = cell
    left = SNAKE_BOARD_LEFT + (x * SNAKE_CELL_SIZE) + inset
    top = SNAKE_BOARD_TOP + (y * SNAKE_CELL_SIZE) + inset
    right = SNAKE_BOARD_LEFT + ((x + 1) * SNAKE_CELL_SIZE) - inset
    bottom = SNAKE_BOARD_TOP + ((y + 1) * SNAKE_CELL_SIZE) - inset
    return (left, top), (right, bottom)


def draw_snake_game_scene(frame: np.ndarray, mode_state: ModeState) -> None:
    frame[:] = (18, 21, 22)
    board_right = SNAKE_BOARD_LEFT + (SNAKE_COLS * SNAKE_CELL_SIZE)
    board_bottom = SNAKE_BOARD_TOP + (SNAKE_ROWS * SNAKE_CELL_SIZE)

    cv2.rectangle(
        frame,
        (SNAKE_BOARD_LEFT - 5, SNAKE_BOARD_TOP - 5),
        (board_right + 5, board_bottom + 5),
        (52, 66, 60),
        -1,
    )
    cv2.rectangle(frame, (SNAKE_BOARD_LEFT, SNAKE_BOARD_TOP), (board_right, board_bottom), (28, 42, 34), -1)
    cv2.rectangle(frame, (SNAKE_BOARD_LEFT, SNAKE_BOARD_TOP), (board_right, board_bottom), (140, 185, 125), 2)

    for x in range(1, SNAKE_COLS):
        grid_x = SNAKE_BOARD_LEFT + (x * SNAKE_CELL_SIZE)
        cv2.line(frame, (grid_x, SNAKE_BOARD_TOP), (grid_x, board_bottom), (35, 51, 42), 1)
    for y in range(1, SNAKE_ROWS):
        grid_y = SNAKE_BOARD_TOP + (y * SNAKE_CELL_SIZE)
        cv2.line(frame, (SNAKE_BOARD_LEFT, grid_y), (board_right, grid_y), (35, 51, 42), 1)

    for obstacle in mode_state.snake_obstacles:
        top_left, bottom_right = snake_cell_rect(obstacle, 0)
        cv2.rectangle(frame, top_left, bottom_right, (78, 92, 86), -1)
        cv2.rectangle(frame, top_left, bottom_right, (130, 155, 142), 1)

    food_top_left, food_bottom_right = snake_cell_rect(mode_state.snake_food, 3)
    cv2.rectangle(frame, food_top_left, food_bottom_right, (30, 165, 230), -1)
    cv2.rectangle(frame, food_top_left, food_bottom_right, (160, 240, 255), 1)

    for idx, cell in enumerate(reversed(mode_state.snake_cells)):
        top_left, bottom_right = snake_cell_rect(cell, 2)
        if idx == len(mode_state.snake_cells) - 1:
            fill = (100, 245, 145)
            edge = (220, 255, 220)
        else:
            fill = (62, 178, 96)
            edge = (140, 225, 150)
        cv2.rectangle(frame, top_left, bottom_right, fill, -1)
        cv2.rectangle(frame, top_left, bottom_right, edge, 1)

    if mode_state.snake_game_over:
        overlay = frame.copy()
        cv2.rectangle(overlay, (SNAKE_BOARD_LEFT + 116, SNAKE_BOARD_TOP + 140), (board_right - 116, SNAKE_BOARD_TOP + 244), (20, 24, 28), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (SNAKE_BOARD_LEFT + 116, SNAKE_BOARD_TOP + 140), (board_right - 116, SNAKE_BOARD_TOP + 244), (80, 190, 255), 2)
        cv2.putText(frame, "CRASH", (SNAKE_BOARD_LEFT + 216, SNAKE_BOARD_TOP + 184), cv2.FONT_HERSHEY_SIMPLEX, 0.98, (80, 220, 255), 2)
        cv2.putText(frame, "Point thumb to restart", (SNAKE_BOARD_LEFT + 158, SNAKE_BOARD_TOP + 222), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 245, 230), 1)


def draw_snake_game_overlay(frame: np.ndarray, status: SnakeGameStatus) -> None:
    panel_left = 20
    panel_top = 136
    panel_right = 176
    panel_bottom = panel_top + 172
    cv2.rectangle(frame, (panel_left, panel_top), (panel_right, panel_bottom), (24, 32, 30), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (panel_right, panel_bottom), (130, 210, 150), 2)
    cv2.putText(frame, "SNAKE", (panel_left + 18, panel_top + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 250, 235), 2)
    state = "CRASHED" if status.game_over else ("HAND" if status.hand_active else "WAIT")
    cv2.putText(frame, state, (panel_left + 18, panel_top + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 120), 1)
    cv2.putText(frame, f"Score {status.score}", (panel_left + 18, panel_top + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 220, 255), 1)
    cv2.putText(frame, f"Level {status.level}", (panel_left + 18, panel_top + 126), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 255, 190), 1)
    cv2.putText(frame, status.direction, (panel_left + 18, panel_top + 154), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 230, 245), 1)


def draw_mode_ui(frame: np.ndarray, mode_state: ModeState, ui_status: ModeUiStatus) -> None:
    rects = mode_button_rects()
    panel_left = MODE_BUTTON_LEFT - 12
    panel_top = MODE_BUTTON_TOP - 24
    panel_right = MODE_BUTTON_LEFT + (MODE_BUTTON_COLUMNS * MODE_BUTTON_WIDTH) + ((MODE_BUTTON_COLUMNS - 1) * MODE_BUTTON_GAP) + 12
    panel_bottom = mode_ui_bottom() + 12

    cv2.rectangle(frame, (panel_left, panel_top), (panel_right, panel_bottom), (28, 30, 38), -1)
    cv2.rectangle(frame, (panel_left, panel_top), (panel_right, panel_bottom), (120, 220, 255), 1)
    cv2.putText(frame, "Modes 2-7", (MODE_BUTTON_LEFT, MODE_BUTTON_TOP - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 255, 190), 1)

    for mode, rect in rects:
        left, top, right, bottom = rect
        is_selected = mode_state.mode_label() == mode
        fill = (48, 56, 70)
        border = (120, 220, 255)
        text_color = (230, 235, 245)
        if is_selected:
            fill = (62, 102, 128)
            border = (120, 255, 180)
        cv2.rectangle(frame, (left, top), (right, bottom), fill, -1)
        cv2.rectangle(frame, (left, top), (right, bottom), border, 2)
        hotkey = mode_hotkey(mode)
        label = f"{hotkey} {mode.replace('_', ' ')}"
        text_scale = 0.58
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, 2)[0]
        max_text_width = MODE_BUTTON_WIDTH - 12
        if text_size[0] > max_text_width:
            text_scale = max(0.45, text_scale * (max_text_width / text_size[0]))
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, 2)[0]
        text_x = left + (MODE_BUTTON_WIDTH - text_size[0]) // 2
        text_y = top + (MODE_BUTTON_HEIGHT + text_size[1]) // 2 - 4
        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_color, 2)


def annotate_frame(
    frame: np.ndarray,
    camera_status: str,
    result: DetectionResult,
    mode_state: ModeState,
    ui_status: ModeUiStatus,
    keyboard_status: KeyboardStatus,
    mouse_status: MouseStatus,
    scroll_status: ScrollStatus,
    window_status: WindowStatus,
    game_status: GameStatus,
    space_status: SpaceGameStatus,
    snake_status: SnakeGameStatus,
    mouse: MouseController,
) -> np.ndarray:
    output = frame.copy()
    summary = "NO HAND"

    if mode_state.is_space_game_mode():
        draw_space_game_scene(output, mode_state)
    elif mode_state.is_snake_game_mode():
        draw_snake_game_scene(output, mode_state)
    elif mode_state.is_game_mode():
        draw_game_scene(output, mode_state)

    if result.hand_landmarks:
        labels = []
        for idx, hand_landmarks in enumerate(result.hand_landmarks, start=1):
            if not mode_state.is_camera_game_mode():
                draw_landmarks(output, hand_landmarks)
            if (
                is_volume_gesture(hand_landmarks)
                and not mode_state.is_mouse_mode()
                and not mode_state.is_camera_game_mode()
            ):
                pose = mode_state.mode_label()
            else:
                pose = classify_hand_pose(hand_landmarks)
            handedness = mirrored_handedness(hand_label(result, idx - 1))
            if not mode_state.is_camera_game_mode():
                tip_x, tip_y = fingertip_position(hand_landmarks)
                thumb_x, thumb_y = thumb_position(hand_landmarks)
                cv2.circle(output, (tip_x, tip_y), 10, (0, 255, 255), -1)
                cv2.circle(output, (thumb_x, thumb_y), 10, (255, 180, 0), -1)
                cv2.line(output, (thumb_x, thumb_y), (tip_x, tip_y), (255, 220, 120), 3)
            if not mode_state.is_camera_game_mode():
                cv2.putText(
                    output,
                    f"Hand {idx} ({handedness}): {pose}",
                    (20, 70 + ((idx - 1) * 32)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            labels.append(pose)
        summary = ", ".join(labels)

    cv2.putText(output, "Hand Recognition", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(output, f"Mode: {mode_state.mode_label()}", (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2)
    cv2.putText(output, f"Status: {summary}", (20, FRAME_HEIGHT - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 120), 2)
    cv2.putText(output, camera_status, (20, FRAME_HEIGHT - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1)
    if mode_state.is_keyboard_mode():
        status_message = keyboard_status.message
    elif mode_state.is_scroll_mode():
        status_message = scroll_status.message
    elif mode_state.is_window_mode():
        status_message = window_status.message
    elif mode_state.is_game_mode():
        status_message = game_status.message
    elif mode_state.is_space_game_mode():
        status_message = space_status.message
    elif mode_state.is_snake_game_mode():
        status_message = snake_status.message
    else:
        status_message = mouse_status.message
    cv2.putText(output, status_message, (20, FRAME_HEIGHT - 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 255), 1)
    help_y = mode_ui_bottom() + 28
    if mode_state.is_scroll_mode():
        cv2.putText(output, "SCROLL mode is dedicated to macOS volume control", (20, help_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    elif mode_state.is_window_mode():
        cv2.putText(output, "WINDOW mode: only the window-swap gesture is active", (20, help_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    elif mode_state.is_game_mode():
        cv2.putText(output, "GAME mode: aim with index finger, move thumb to shoot, avoid bombs", (20, help_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    elif mode_state.is_space_game_mode():
        cv2.putText(output, "SPACE mode: open hand to fly, close fist to shoot, collect ammo", (20, help_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    elif mode_state.is_snake_game_mode():
        cv2.putText(output, "Point right thumb to steer", (SNAKE_BOARD_LEFT, SNAKE_BOARD_TOP - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    else:
        cv2.putText(output, "Right hand open -> close -> open, then move left/right to switch", (20, help_y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
        cv2.putText(output, "Both hands close -> open -> close: open applications page", (20, help_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (190, 255, 190), 1)
    if not mode_state.is_space_game_mode() and not mode_state.is_snake_game_mode():
        draw_mode_ui(output, mode_state, ui_status)
    if mode_state.is_keyboard_mode():
        draw_keyboard_overlay(output, keyboard_status)
    elif mode_state.is_scroll_mode():
        draw_scroll_overlay(output, scroll_status)
    elif mode_state.is_window_mode():
        draw_window_overlay(output, window_status)
    elif mode_state.is_game_mode():
        draw_game_overlay(output, game_status)
    elif mode_state.is_space_game_mode():
        draw_space_game_overlay(output, space_status)
    elif mode_state.is_snake_game_mode():
        draw_snake_game_overlay(output, snake_status)
    else:
        draw_mouse_overlay(output, mouse_status, mouse)
    return output


def main() -> None:
    detector = create_detector()
    keyboard = KeyboardController()
    mouse = MouseController()
    volume = VolumeController()
    window = WindowController()
    mode_state = ModeState()
    cap = None
    camera_status = "Camera not initialized"

    try:
        cap, camera_status = open_camera()
    except RuntimeError as exc:
        camera_status = str(exc)

    window_name = "Hand Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, FRAME_WIDTH, FRAME_HEIGHT)
    timestamp_ms = 0

    try:
        while True:
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
            else:
                ret, frame = False, None

            if ret and frame is not None:
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(rgb_frame, timestamp_ms)
                timestamp_ms += 33
                ui_status = process_mode_ui(result, mode_state)
                window_switch_message = None
                applications_message = None
                if (
                    not mode_state.is_scroll_mode()
                    and not mode_state.is_window_mode()
                    and not mode_state.is_camera_game_mode()
                ):
                    applications_message = process_applications_gesture(result, window, mode_state)
                keyboard_status = KeyboardStatus(False, None, "IDLE", mode_state.last_mode_message)
                mouse_status = MouseStatus(False, mouse.dragging, mode_state.last_mode_message, mouse.cursor_x, mouse.cursor_y)
                scroll_status = ScrollStatus(False, "IDLE", mode_state.last_mode_message, volume.last_known_level)
                window_status = WindowStatus(False, "IDLE", mode_state.last_mode_message)
                game_status = GameStatus(
                    False,
                    False,
                    mode_state.last_mode_message,
                    0,
                    0,
                    mode_state.game_aim_dx,
                    mode_state.game_aim_dy,
                    mode_state.game_score,
                    active_game_fruit_count(mode_state),
                    0,
                    active_game_bomb_count(mode_state),
                    False,
                )
                space_status = SpaceGameStatus(
                    False,
                    False,
                    mode_state.last_mode_message,
                    mode_state.space_score,
                    mode_state.space_lives,
                    mode_state.space_ammo,
                    len(mode_state.space_enemies),
                    len(mode_state.space_ammo_packs),
                )
                snake_status = SnakeGameStatus(
                    False,
                    False,
                    mode_state.last_mode_message,
                    mode_state.snake_score,
                    mode_state.snake_level,
                    len(mode_state.snake_cells),
                    snake_direction_name(mode_state.snake_direction),
                    mode_state.snake_game_over,
                )
                if mode_state.is_keyboard_mode():
                    keyboard_status = process_keyboard_gesture(result, keyboard, mode_state, ui_status.pinch_consumed)
                elif mode_state.is_scroll_mode():
                    scroll_status = process_scroll_gesture(result, volume, mouse, mode_state, ui_status.pinch_consumed)
                elif mode_state.is_window_mode():
                    window_status = process_window_mode_gesture(result, window, mode_state)
                elif mode_state.is_game_mode():
                    game_status = process_game_gesture(result, mouse, mode_state)
                elif mode_state.is_space_game_mode():
                    space_status = process_space_game_gesture(result, mouse, mode_state)
                elif mode_state.is_snake_game_mode():
                    snake_status = process_snake_game_gesture(result, mouse, mode_state)
                else:
                    mouse_status = process_mouse_gesture(result, mouse, mode_state, ui_status.pinch_consumed)
                if ui_status.message is not None:
                    if mode_state.is_keyboard_mode():
                        keyboard_status.message = ui_status.message
                    elif mode_state.is_scroll_mode():
                        scroll_status.message = ui_status.message
                    elif mode_state.is_window_mode():
                        window_status.message = ui_status.message
                    elif mode_state.is_game_mode():
                        game_status.message = ui_status.message
                    elif mode_state.is_space_game_mode():
                        space_status.message = ui_status.message
                    elif mode_state.is_snake_game_mode():
                        snake_status.message = ui_status.message
                    else:
                        mouse_status.message = ui_status.message
                if window_switch_message is not None:
                    if mode_state.is_keyboard_mode():
                        keyboard_status.message = window_switch_message
                    elif mode_state.is_scroll_mode():
                        scroll_status.message = window_switch_message
                    elif mode_state.is_window_mode():
                        window_status.message = window_switch_message
                    elif mode_state.is_game_mode():
                        game_status.message = window_switch_message
                    elif mode_state.is_space_game_mode():
                        space_status.message = window_switch_message
                    elif mode_state.is_snake_game_mode():
                        snake_status.message = window_switch_message
                    else:
                        mouse_status.message = window_switch_message
                if applications_message is not None:
                    if mode_state.is_keyboard_mode():
                        keyboard_status.message = applications_message
                    elif mode_state.is_scroll_mode():
                        scroll_status.message = applications_message
                    elif mode_state.is_window_mode():
                        window_status.message = applications_message
                    elif mode_state.is_game_mode():
                        game_status.message = applications_message
                    elif mode_state.is_space_game_mode():
                        space_status.message = applications_message
                    elif mode_state.is_snake_game_mode():
                        snake_status.message = applications_message
                    else:
                        mouse_status.message = applications_message
                display_frame = annotate_frame(frame, camera_status, result, mode_state, ui_status, keyboard_status, mouse_status, scroll_status, window_status, game_status, space_status, snake_status, mouse)
            else:
                if mouse.dragging:
                    mouse.mouse_up()
                display_frame = camera_status_frame(camera_status, FRAME_WIDTH, FRAME_HEIGHT)

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF
            mode_message = process_mode_hotkey(key, mode_state)
            if mode_message is not None:
                mode_state.last_mode_message = mode_message
            if key == 27:
                break
    finally:
        if mouse.dragging:
            mouse.mouse_up()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()
