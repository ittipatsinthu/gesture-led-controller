"""Transparent Overlay HUD renderer with ROI glow optimization and mode previews."""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np

from .hand_detector import DetectionResult, FINGERTIP_INDICES, HAND_CONNECTIONS

# Colors in BGR
COL_DARK_GLASS = (32, 24, 18)
COL_BORDER = (110, 95, 80)
COL_WHITE = (255, 255, 255)
COL_MUTED = (180, 170, 160)
COL_CYAN = (238, 211, 34)
COL_CYAN_SOFT = (250, 230, 140)
COL_GREEN = (94, 197, 34)
COL_GREEN_GLOW = (150, 240, 110)
COL_AMBER = (36, 175, 245)
COL_LED_OFF = (68, 56, 48)
COL_GRAY_DOT = (130, 115, 105)

FONT = cv2.FONT_HERSHEY_SIMPLEX
BLINK_INTERVAL_SEC = 0.25
SWEEP_DURATION_SEC = 1.14  # Matches Arduino 19 steps * 60 ms

# Cache rounded-rectangle boolean masks and contours keyed by (height, width, radius)
_MASK_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, list[np.ndarray]]] = {}
_MAX_MASK_CACHE = 32


def fit_frame_to_canvas(frame: np.ndarray, target_w: int = 1280, target_h: int = 720) -> np.ndarray:
    """Center-crop and resize webcam frame to crisp 16:9 HD without distortion."""
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame

    target_ratio = target_w / target_h
    src_ratio = w / h

    if src_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        cropped = frame[:, x0 : x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        cropped = frame[y0 : y0 + new_h, :]

    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _get_rounded_rect_mask_and_contours(
    height: int,
    width: int,
    radius: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    key = (height, width, radius)
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached

    mask = np.zeros((height, width), dtype=np.uint8)
    r = max(0, min(radius, width // 2, height // 2))

    cv2.rectangle(mask, (r, 0), (width - r, height), 255, -1)
    cv2.rectangle(mask, (0, r), (width, height - r), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1)
    cv2.circle(mask, (width - r, r), r, 255, -1)
    cv2.circle(mask, (r, height - r), r, 255, -1)
    cv2.circle(mask, (width - r, height - r), r, 255, -1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_bool = mask > 0

    if len(_MASK_CACHE) >= _MAX_MASK_CACHE:
        _MASK_CACHE.clear()
    _MASK_CACHE[key] = (mask_bool, list(contours))
    return _MASK_CACHE[key]


def _draw_glass_panel(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    radius: int = 18,
    alpha: float = 0.68,
    color: tuple[int, int, int] = COL_DARK_GLASS,
    border_color: tuple[int, int, int] = COL_BORDER,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return

    roi = canvas[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    mask_bool, contours = _get_rounded_rect_mask_and_contours(rh, rw, radius)

    tinted = np.empty_like(roi)
    tinted[:] = color
    blended = cv2.addWeighted(tinted, alpha, roi, 1.0 - alpha, 0)
    roi[mask_bool] = blended[mask_bool]
    cv2.drawContours(roi, contours, -1, border_color, 1, cv2.LINE_AA)


def _draw_hand_skeleton(canvas: np.ndarray, detection: DetectionResult) -> None:
    """Draw minimalist cyan/white hand skeleton using ROI-scoped glow blending."""
    if not detection.hands:
        return

    h, w = canvas.shape[:2]
    xs = [pt[0] for hand in detection.hands for pt in hand.landmarks_px]
    ys = [pt[1] for hand in detection.hands for pt in hand.landmarks_px]
    pad = 24
    gx1 = max(0, min(xs) - pad)
    gy1 = max(0, min(ys) - pad)
    gx2 = min(w, max(xs) + pad + 1)
    gy2 = min(h, max(ys) + pad + 1)
    if gx2 <= gx1 or gy2 <= gy1:
        return

    roi = canvas[gy1:gy2, gx1:gx2]
    glow_roi = roi.copy()
    tip_set = set(FINGERTIP_INDICES)

    for hand in detection.hands:
        pts = hand.landmarks_px
        local_pts = [(px - gx1, py - gy1) for px, py in pts]

        for a, b in HAND_CONNECTIONS:
            cv2.line(glow_roi, local_pts[a], local_pts[b], COL_CYAN, 3, cv2.LINE_AA)
            cv2.line(roi, local_pts[a], local_pts[b], COL_CYAN_SOFT, 1, cv2.LINE_AA)

        for i, lpt in enumerate(local_pts):
            if i not in tip_set:
                cv2.circle(roi, lpt, 3, COL_CYAN_SOFT, -1, cv2.LINE_AA)

        for finger_idx, tip_landmark_idx in enumerate(FINGERTIP_INDICES):
            lpt = local_pts[tip_landmark_idx]
            if hand.extended[finger_idx]:
                cv2.circle(glow_roi, lpt, 16, COL_CYAN, -1, cv2.LINE_AA)
                cv2.circle(roi, lpt, 9, COL_CYAN, -1, cv2.LINE_AA)
                cv2.circle(roi, lpt, 4, COL_WHITE, -1, cv2.LINE_AA)
            else:
                cv2.circle(roi, lpt, 5, COL_GRAY_DOT, -1, cv2.LINE_AA)

    cv2.addWeighted(glow_roi, 0.28, roi, 0.72, 0, dst=roi)


def _scale_color(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    f = max(0.0, min(1.0, factor))
    return (
        int(COL_LED_OFF[0] + (color[0] - COL_LED_OFF[0]) * f),
        int(COL_LED_OFF[1] + (color[1] - COL_LED_OFF[1]) * f),
        int(COL_LED_OFF[2] + (color[2] - COL_LED_OFF[2]) * f),
    )


def _compute_led_states(
    stable_total: int,
    now: float,
    test_started_at: Optional[float],
    mode: str = "COUNT",
    brightness: int = 255,
) -> tuple[list[float], str, tuple[int, int, int]]:
    """Return 10 virtual LED intensities (0.0..1.0) and status badge matching Arduino behavior."""
    norm_mode = mode.upper()
    brt_scale = max(0.0, min(1.0, brightness / 255.0))

    if test_started_at is not None:
        elapsed = now - test_started_at
        if elapsed < SWEEP_DURATION_SEC:
            step = int(elapsed / 0.06)
            idx = step if step < 10 else max(0, 18 - step)
            levels = [brt_scale if i == idx else 0.0 for i in range(10)]
            return levels, "TEST SWEEP", COL_AMBER

    if stable_total <= 0:
        label = "STANDBY" if norm_mode == "COUNT" else f"{norm_mode} OFF"
        return [0.0] * 10, label, COL_MUTED

    if norm_mode == "WAVE":
        if stable_total == 1:
            pulse = 1.0 if (int(now / BLINK_INTERVAL_SEC) % 2) == 0 else 0.25
            levels = [pulse * brt_scale] + [0.0] * 9
            return levels, "WAVE", COL_CYAN
        span = min(10, stable_total)
        period = max(1, 2 * (span - 1))
        step = int(now / 0.075) % period
        head = step if step < span else period - step
        levels = [0.0] * 10
        levels[head] = brt_scale
        return levels, "WAVE", COL_CYAN

    if norm_mode == "BREATH":
        phase = (math.sin(now * 3.8) + 1.0) * 0.5
        intensity = (0.12 + 0.88 * phase) * brt_scale
        levels = [intensity if i < stable_total else 0.0 for i in range(10)]
        return levels, "BREATH", COL_GREEN_GLOW

    if norm_mode == "BINARY":
        levels = []
        for i in range(10):
            bit_pos = 9 - i
            is_set = bit_pos < 8 and bool((stable_total >> bit_pos) & 0x01)
            levels.append(brt_scale if is_set else 0.0)
        return levels, "BINARY", COL_AMBER

    # Default COUNT mode
    if stable_total >= 10:
        blink_on = (int(now / BLINK_INTERVAL_SEC) % 2) == 0
        val = brt_scale if blink_on else 0.0
        return [val] * 10, "BLINK ALL", COL_GREEN

    levels = [brt_scale if i < stable_total else 0.0 for i in range(10)]
    return levels, "ACTIVE", COL_CYAN


def format_serial_error_hint(serial_error: Optional[str]) -> str:
    """Translate raw pyserial exception strings into concise actionable HUD hints."""
    if not serial_error:
        return ""
    lower = serial_error.lower()
    if "permission" in lower:
        return "Check USB permission (dialout)"
    if any(k in lower for k in ("busy", "resource", "access is denied", "in use")):
        return "Serial port busy (close Serial Monitor)"
    return serial_error[:44]


class HudRenderer:
    """Renders the Transparent Overlay HUD onto webcam frames."""

    def __init__(
        self,
        show_fps: bool = True,
        show_skeleton: bool = True,
        show_debug: bool = False,
    ) -> None:
        self.show_fps = show_fps
        self.show_skeleton = show_skeleton
        self.show_debug = show_debug
        self._test_started_at: Optional[float] = None
        self._toast_text: Optional[str] = None
        self._toast_until: float = 0.0
        self._last_frame_at: Optional[float] = None
        self._fps_ema: float = 0.0

    def trigger_test_animation(self) -> None:
        self._test_started_at = time.monotonic()

    def notify(self, text: str, duration_sec: float = 1.6) -> None:
        """Display a transient status banner near the top center of the HUD."""
        self._toast_text = text
        self._toast_until = time.monotonic() + duration_sec

    def _update_fps(self, now: float) -> float:
        if self._last_frame_at is not None:
            dt = now - self._last_frame_at
            if dt > 0.001:
                inst = 1.0 / dt
                self._fps_ema = inst if self._fps_ema == 0.0 else (self._fps_ema * 0.85 + inst * 0.15)
        self._last_frame_at = now
        return self._fps_ema

    def render(
        self,
        mirrored_frame: np.ndarray,
        detection: DetectionResult,
        arduino_connected: bool,
        arduino_ready: bool,
        port_name: Optional[str],
        serial_error: Optional[str] = None,
        led_mode: str = "COUNT",
        brightness: int = 255,
        gesture_commands_enabled: bool = True,
        watchdog_tripped: bool = False,
    ) -> np.ndarray:
        canvas = mirrored_frame.copy()
        h, w = canvas.shape[:2]
        now = time.monotonic()
        fps = self._update_fps(now)

        if self._test_started_at is not None and (now - self._test_started_at) >= SWEEP_DURATION_SEC:
            self._test_started_at = None

        # 1. Hand skeleton overlay (ROI-optimized)
        if self.show_skeleton:
            _draw_hand_skeleton(canvas, detection)

        # 2. Top-left Arduino status pill
        if arduino_connected and arduino_ready:
            if watchdog_tripped:
                pill_text = f"ARDUINO: WATCHDOG STANDBY ({port_name})"
                dot_color = COL_AMBER
            else:
                pill_text = f"ARDUINO: CONNECTED ({port_name})"
                dot_color = COL_GREEN
        elif arduino_connected:
            pill_text = f"ARDUINO: SYNCING ({port_name})"
            dot_color = COL_CYAN
        else:
            pill_text = "SIMULATION MODE (NO BOARD)"
            dot_color = COL_AMBER

        (tw, _), _ = cv2.getTextSize(pill_text, FONT, 0.55, 1)
        pill_x1, pill_y1 = 28, 24
        pill_x2 = min(w - 28, pill_x1 + tw + 60)
        pill_y2 = pill_y1 + 42
        _draw_glass_panel(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), radius=20, alpha=0.65)
        cv2.circle(canvas, (pill_x1 + 22, (pill_y1 + pill_y2) // 2), 6, dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            pill_text,
            (pill_x1 + 38, pill_y1 + 27),
            FONT,
            0.55,
            COL_WHITE,
            1,
            cv2.LINE_AA,
        )

        if not arduino_connected and serial_error:
            err_hint = format_serial_error_hint(serial_error)
            if err_hint:
                cv2.putText(canvas, err_hint, (pill_x1 + 8, pill_y2 + 22), FONT, 0.46, COL_AMBER, 1, cv2.LINE_AA)

        # 3. Top-right telemetry pill (FPS / Brightness / Gesture toggle)
        brt_pct = int(round((max(0, min(255, brightness)) / 255.0) * 100))
        gest_state = "ON" if gesture_commands_enabled else "OFF"
        parts = []
        if self.show_fps:
            parts.append(f"FPS:{fps:4.1f}")
        parts.append(f"BRT:{brt_pct}%")
        parts.append(f"GEST:{gest_state}")
        tele_text = "  |  ".join(parts)
        (ttw, _), _ = cv2.getTextSize(tele_text, FONT, 0.50, 1)
        tele_x2 = w - 28
        tele_x1 = max(pill_x2 + 16, tele_x2 - ttw - 36)
        _draw_glass_panel(canvas, (tele_x1, pill_y1), (tele_x2, pill_y2), radius=18, alpha=0.62)
        cv2.putText(
            canvas,
            tele_text,
            (tele_x1 + 18, pill_y1 + 27),
            FONT,
            0.50,
            COL_CYAN_SOFT,
            1,
            cv2.LINE_AA,
        )

        # 4. Transient notification toast or active gesture badge
        toast_str = None
        if self._toast_text and now < self._toast_until:
            toast_str = self._toast_text
        elif detection.gesture_action and detection.gesture_action.active_gesture:
            toast_str = detection.gesture_action.active_gesture

        if toast_str:
            (ntw, _), _ = cv2.getTextSize(toast_str, FONT, 0.54, 1)
            nx1 = (w - ntw) // 2 - 22
            nx2 = (w + ntw) // 2 + 22
            ny1 = 80
            ny2 = 116
            _draw_glass_panel(canvas, (nx1, ny1), (nx2, ny2), radius=16, alpha=0.72, border_color=COL_CYAN)
            cv2.putText(canvas, toast_str, (nx1 + 22, ny1 + 24), FONT, 0.54, COL_WHITE, 1, cv2.LINE_AA)

        # 5. Optional Debug panel ([D] key)
        if self.show_debug:
            dbg_y1 = pill_y2 + 32
            dbg_y2 = dbg_y1 + 92
            _draw_glass_panel(canvas, (pill_x1, dbg_y1), (pill_x1 + 330, dbg_y2), radius=14, alpha=0.68)
            lines = [
                f"RAW:{detection.raw_total}  STABLE:{detection.stable_total}  PALM:{detection.max_palm_px:.0f}px",
                f"MODE:{led_mode}  BRT:{brightness}/255  SKEL:{'ON' if self.show_skeleton else 'OFF'}",
                "[+/-] Brt  [M] Mode  [S] Skel  [G] Gest  [F] Full",
            ]
            for idx, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (pill_x1 + 14, dbg_y1 + 26 + idx * 24),
                    FONT,
                    0.44,
                    COL_MUTED if idx == 2 else COL_WHITE,
                    1,
                    cv2.LINE_AA,
                )

        # 6. Bottom frosted-dark HUD bar
        bar_margin_x = 44
        bar_h = 112
        bar_y2 = h - 24
        bar_y1 = bar_y2 - bar_h
        bar_x1 = bar_margin_x
        bar_x2 = w - bar_margin_x
        _draw_glass_panel(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), radius=22, alpha=0.72)

        # Left: Total counter (00..10 / 10) + L/R breakdown
        count_str = f"{detection.stable_total:02d}"
        cv2.putText(canvas, count_str, (bar_x1 + 26, bar_y1 + 70), FONT, 2.0, COL_WHITE, 3, cv2.LINE_AA)
        cv2.putText(canvas, "/ 10", (bar_x1 + 138, bar_y1 + 48), FONT, 0.8, COL_MUTED, 2, cv2.LINE_AA)
        lr_str = f"L:{detection.left_count}  R:{detection.right_count}"
        cv2.putText(canvas, lr_str, (bar_x1 + 138, bar_y1 + 80), FONT, 0.56, COL_MUTED, 1, cv2.LINE_AA)

        # Center: 10 Virtual LED indicators synced with Arduino (ROI-scoped glow)
        led_levels, mode_label, mode_color = _compute_led_states(
            detection.stable_total,
            now,
            self._test_started_at,
            mode=led_mode,
            brightness=brightness,
        )
        led_spacing = 46
        leds_total_w = 9 * led_spacing
        led_start_x = (w // 2) - (leds_total_w // 2) + 20
        led_y = bar_y1 + 56

        rx1 = max(0, led_start_x - 28)
        rx2 = min(w, led_start_x + leds_total_w + 28)
        ry1 = max(0, led_y - 28)
        ry2 = min(h, led_y + 28)
        led_roi = canvas[ry1:ry2, rx1:rx2]
        led_glow = led_roi.copy()

        for i, level in enumerate(led_levels):
            lx = led_start_x + i * led_spacing
            local_x = lx - rx1
            local_y = led_y - ry1
            if level > 0.01:
                fill_col = _scale_color(COL_GREEN, level)
                glow_col = _scale_color(COL_GREEN_GLOW, level)
                cv2.circle(led_glow, (local_x, local_y), 21, glow_col, -1, cv2.LINE_AA)
                cv2.circle(led_roi, (local_x, local_y), 14, fill_col, -1, cv2.LINE_AA)
                cv2.circle(led_roi, (local_x - 4, local_y - 4), 4, glow_col, -1, cv2.LINE_AA)
            else:
                cv2.circle(led_roi, (local_x, local_y), 14, COL_LED_OFF, -1, cv2.LINE_AA)
                cv2.circle(led_roi, (local_x, local_y), 14, COL_BORDER, 1, cv2.LINE_AA)
        cv2.addWeighted(led_glow, 0.25, led_roi, 0.75, 0, dst=led_roi)

        # Right: Mode pill + key hints
        badge_x2 = bar_x2 - 28
        badge_x1 = badge_x2 - 168
        badge_y1 = bar_y1 + 20
        badge_y2 = badge_y1 + 40
        _draw_glass_panel(
            canvas,
            (badge_x1, badge_y1),
            (badge_x2, badge_y2),
            radius=12,
            alpha=0.55,
            color=(52, 42, 34),
            border_color=mode_color,
        )
        (mw, mh), _ = cv2.getTextSize(mode_label, FONT, 0.54, 2)
        tx = badge_x1 + (badge_x2 - badge_x1 - mw) // 2
        ty = badge_y1 + (badge_y2 - badge_y1 + mh) // 2
        cv2.putText(canvas, mode_label, (tx, ty), FONT, 0.54, mode_color, 2, cv2.LINE_AA)

        hint_text = "[Q] Quit  [T] Test  [M] Mode"
        (hw, _), _ = cv2.getTextSize(hint_text, FONT, 0.44, 1)
        hx = badge_x1 + (badge_x2 - badge_x1 - hw) // 2
        cv2.putText(canvas, hint_text, (hx, badge_y2 + 26), FONT, 0.44, COL_MUTED, 1, cv2.LINE_AA)

        return canvas
