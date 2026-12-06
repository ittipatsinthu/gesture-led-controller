"""Two-hand finger counter and gesture command detector built on MediaPipe HandLandmarker."""

from __future__ import annotations

import math
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# 21 standard MediaPipe hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm base
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
# (mcp_idx, pip_idx, tip_idx) for Index, Middle, Ring, Pinky
NON_THUMB_FINGERS: tuple[tuple[int, int, int], ...] = (
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
)


@dataclass(frozen=True)
class HandInfo:
    """Detected single hand landmarks and per-finger extension state."""

    side: str  # "L" or "R" in mirrored user view
    landmarks_px: list[tuple[int, int]]
    extended: tuple[bool, bool, bool, bool, bool]  # Thumb, Index, Middle, Ring, Pinky
    count: int


@dataclass(frozen=True)
class GestureAction:
    """High-level gesture command events detected from hand poses."""

    cycle_mode: bool = False
    brightness: Optional[int] = None
    active_gesture: Optional[str] = None


@dataclass(frozen=True)
class DetectionResult:
    """Aggregated two-hand detection and debounced total finger count."""

    hands: list[HandInfo]
    left_count: int
    right_count: int
    raw_total: int
    stable_total: int
    max_palm_px: float = 0.0
    gesture_action: Optional[GestureAction] = None


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _joint_cosine(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Return cosine of angle between vectors (a->b) and (b->c); 1.0 = perfectly straight."""
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    mag1 = math.hypot(v1x, v1y)
    mag2 = math.hypot(v2x, v2y)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (mag1 * mag2)


def ensure_model_file(model_path: Path) -> Path:
    """Return existing model path or download it if missing on a target machine."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading MediaPipe hand model to {model_path} ...")
    tmp_path = model_path.with_suffix(".tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    print("[INFO] Model download complete.")
    return model_path


def count_extended_fingers(
    landmarks_px: list[tuple[int, int]],
) -> tuple[bool, bool, bool, bool, bool]:
    """
    Determine which of the 5 fingers are raised using rotation-invariant
    distances combined with joint-straightness angles.
    """
    pts = [(float(x), float(y)) for x, y in landmarks_px]
    wrist = pts[0]
    index_mcp = pts[5]
    pinky_mcp = pts[17]
    palm_width = max(_dist(index_mcp, pinky_mcp), 1.0)

    # Thumb: extended when tip (4) moves clear of pinky/index knuckles and joint is straight
    thumb_mcp = pts[2]
    thumb_ip = pts[3]
    thumb_tip = pts[4]
    thumb_up = (
        _dist(thumb_tip, pinky_mcp) > _dist(thumb_ip, pinky_mcp) * 1.08
        and _dist(thumb_tip, index_mcp) > palm_width * 0.52
        and _joint_cosine(thumb_mcp, thumb_ip, thumb_tip) > 0.35
    )

    # Index, Middle, Ring, Pinky: distance from wrist + PIP straightness check
    others_up: list[bool] = []
    for mcp_idx, pip_idx, tip_idx in NON_THUMB_FINGERS:
        d_tip = _dist(wrist, pts[tip_idx])
        d_pip = _dist(wrist, pts[pip_idx])
        d_mcp = _dist(wrist, pts[mcp_idx])
        cos_straight = _joint_cosine(pts[mcp_idx], pts[pip_idx], pts[tip_idx])
        others_up.append(
            d_tip > d_pip * 1.12
            and d_tip > d_mcp * 1.15
            and cos_straight > 0.20
        )

    return (thumb_up, others_up[0], others_up[1], others_up[2], others_up[3])


def _resolve_mirrored_side(mp_label: str) -> str:
    """
    In a horizontally flipped (mirror) webcam frame, MediaPipe labels the
    user's physical left hand (on the left side of screen) as 'Right'.
    Invert so 'L' matches the user's left hand / left screen side.
    """
    return "L" if mp_label.lower() == "right" else "R"


def palm_size_px(landmarks_px: list[tuple[int, int]]) -> float:
    """Estimate apparent palm size in pixels for filtering distant background hands."""
    pts = [(float(x), float(y)) for x, y in landmarks_px]
    return max(_dist(pts[0], pts[9]), _dist(pts[5], pts[17]))


def _is_rock_pose(hand: HandInfo) -> bool:
    """True when Index + Pinky are raised and Thumb + Middle + Ring are folded."""
    return hand.extended == (False, True, False, False, True)


def _pinch_brightness_value(hand: HandInfo, frame_height: int) -> Optional[int]:
    """
    Detect an OK-pinch pose (Thumb+Index tips touching while Middle/Ring/Pinky are up)
    and map vertical hand position to LED brightness (30..255).
    """
    _, _, middle_up, ring_up, pinky_up = hand.extended
    if not (middle_up and ring_up and pinky_up):
        return None

    pts = hand.landmarks_px
    palm_w = max(_dist(pts[5], pts[17]), 1.0)
    pinch_dist = _dist(pts[4], pts[8])
    if pinch_dist > palm_w * 0.38:
        return None

    mid_y = (pts[4][1] + pts[8][1]) * 0.5
    norm = 1.0 - max(0.15, min(0.85, mid_y / max(1, frame_height)))
    # Rescale 0.15..0.85 -> 0.0..1.0
    ratio = max(0.0, min(1.0, (norm - 0.15) / 0.70))
    return int(round(30 + ratio * 225))


class GestureCommandTracker:
    """Detects deliberate single-hand gesture commands (Mode Cycle & Pinch Brightness)."""

    def __init__(self, hold_sec: float = 0.55, cooldown_sec: float = 1.6) -> None:
        self._hold_sec = hold_sec
        self._cooldown_sec = cooldown_sec
        self._rock_started_at: Optional[float] = None
        self._last_mode_trigger_at: float = 0.0

    def update(self, hands: list[HandInfo], frame_height: int, now: float) -> GestureAction:
        if len(hands) != 1:
            self._rock_started_at = None
            return GestureAction()

        hand = hands[0]

        if _is_rock_pose(hand):
            if self._rock_started_at is None:
                self._rock_started_at = now
                return GestureAction(active_gesture="HOLD ROCK TO SWITCH MODE")
            held = now - self._rock_started_at
            if held >= self._hold_sec and (now - self._last_mode_trigger_at) >= self._cooldown_sec:
                self._last_mode_trigger_at = now
                self._rock_started_at = None
                return GestureAction(cycle_mode=True, active_gesture="MODE SWITCHED")
            return GestureAction(active_gesture="HOLD ROCK TO SWITCH MODE")

        self._rock_started_at = None

        brightness = _pinch_brightness_value(hand, frame_height)
        if brightness is not None:
            pct = int(round((brightness / 255.0) * 100))
            return GestureAction(brightness=brightness, active_gesture=f"PINCH BRIGHTNESS {pct}%")

        return GestureAction()


class HandDetector:
    """Detects up to two hands and provides a debounced 0..10 finger count."""

    def __init__(
        self,
        model_path: Path,
        stable_frames: int = 2,
        max_num_hands: int = 2,
        min_palm_ratio: float = 0.055,
        grace_hold_sec: float = 0.25,
        enable_gesture_commands: bool = True,
        load_model: bool = True,
    ) -> None:
        self._landmarker = None
        if load_model:
            resolved_model = ensure_model_file(model_path)
            base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

        self._history: deque[int] = deque(maxlen=max(1, stable_frames))
        self._min_palm_ratio = min_palm_ratio
        self._grace_hold_sec = grace_hold_sec
        self._enable_gesture_commands = enable_gesture_commands
        self._gesture_tracker = GestureCommandTracker()
        self._stable_total = 0
        self._held_left = 0
        self._held_right = 0
        self._last_hand_seen_at = 0.0
        self._last_ts_ms = 0

    @property
    def gesture_commands_enabled(self) -> bool:
        return self._enable_gesture_commands

    def set_gesture_commands_enabled(self, enabled: bool) -> None:
        self._enable_gesture_commands = enabled

    def process(self, bgr_mirrored_frame) -> DetectionResult:
        """Run hand landmark detection on a horizontally mirrored BGR frame."""
        if self._landmarker is None:
            raise RuntimeError("HandLandmarker model was not initialized.")

        height, width = bgr_mirrored_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_mirrored_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        candidates: list[tuple[float, HandInfo]] = []
        min_palm_px = height * self._min_palm_ratio
        for idx, hand_lms in enumerate(result.hand_landmarks):
            landmarks_px = [
                (int(lm.x * width), int(lm.y * height)) for lm in hand_lms
            ]
            psize = palm_size_px(landmarks_px)
            if psize < min_palm_px:
                continue

            extended = count_extended_fingers(landmarks_px)
            count = sum(1 for up in extended if up)

            mp_label = "Right"
            if idx < len(result.handedness) and result.handedness[idx]:
                mp_label = result.handedness[idx][0].category_name or "Right"

            side = _resolve_mirrored_side(mp_label)
            candidates.append(
                (
                    psize,
                    HandInfo(
                        side=side,
                        landmarks_px=landmarks_px,
                        extended=extended,
                        count=count,
                    ),
                )
            )

        return self.aggregate_hands(candidates, now=time.monotonic(), frame_height=height)

    def aggregate_hands(
        self,
        candidates: list[tuple[float, HandInfo]],
        now: float,
        frame_height: int = 720,
    ) -> DetectionResult:
        """Select up to 2 largest foreground hands and apply debounce + No-Hand Grace Hold."""
        if len(candidates) > 2:
            candidates = sorted(candidates, key=lambda item: item[0], reverse=True)[:2]

        max_palm_px = max((item[0] for item in candidates), default=0.0)
        detected_hands = [item[1] for item in candidates]
        detected_hands.sort(key=lambda h: h.landmarks_px[0][0])

        if len(detected_hands) == 2 and detected_hands[0].side == detected_hands[1].side:
            detected_hands[0] = HandInfo(
                side="L",
                landmarks_px=detected_hands[0].landmarks_px,
                extended=detected_hands[0].extended,
                count=detected_hands[0].count,
            )
            detected_hands[1] = HandInfo(
                side="R",
                landmarks_px=detected_hands[1].landmarks_px,
                extended=detected_hands[1].extended,
                count=detected_hands[1].count,
            )

        gesture_action: Optional[GestureAction] = None
        if self._enable_gesture_commands:
            gesture_action = self._gesture_tracker.update(detected_hands, frame_height, now)

        left_count = min(5, sum(h.count for h in detected_hands if h.side == "L"))
        right_count = min(5, sum(h.count for h in detected_hands if h.side == "R"))
        raw_total = min(10, left_count + right_count)

        if detected_hands:
            self._last_hand_seen_at = now
            self._held_left = left_count
            self._held_right = right_count
            self._history.append(raw_total)
            if len(self._history) == self._history.maxlen and len(set(self._history)) == 1:
                self._stable_total = raw_total
        else:
            if self._stable_total > 0 and (now - self._last_hand_seen_at) < self._grace_hold_sec:
                # Hold briefly during transient motion blur / missed detection
                left_count = self._held_left
                right_count = self._held_right
            else:
                self._history.clear()
                self._stable_total = 0
                self._held_left = 0
                self._held_right = 0

        return DetectionResult(
            hands=detected_hands,
            left_count=left_count,
            right_count=right_count,
            raw_total=raw_total,
            stable_total=self._stable_total,
            max_palm_px=max_palm_px,
            gesture_action=gesture_action,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
