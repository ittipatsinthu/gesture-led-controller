"""Main entry point for Gesture LED Controller."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import LED_MODES, load_config
from .hand_detector import HandDetector
from .hud_ui import HudRenderer, fit_frame_to_canvas
from .serial_bridge import SerialBridge

WINDOW_TITLE = "Gesture LED Controller"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Control 10 Arduino LEDs using two-hand finger gestures via webcam."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to JSON configuration file (default: config.json)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam device index (overrides config)",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Optional Arduino serial port (auto-detected if omitted)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="Arduino serial baudrate (overrides config)",
    )
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=None,
        help="Consecutive frames required before updating LED count (overrides config)",
    )
    parser.add_argument(
        "--no-gestures",
        action="store_true",
        help="Disable special gesture commands (Rock mode cycle, Pinch brightness)",
    )
    return parser.parse_args()


def open_camera(camera_index: int) -> Optional[cv2.VideoCapture]:
    """Open webcam at 30 FPS using MJPG 1280x720, falling back to 640x480 if needed."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if 0 < fps < 20:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

    return cap


class LatestFrameCamera:
    """Reads webcam frames in a background thread so processing never stalls capture."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._cond = threading.Condition()
        self._stopped = False
        self._ok = True
        self._seq = 0
        self._frame: Optional[np.ndarray] = None
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            with self._cond:
                self._ok = ok
                if ok and frame is not None:
                    self._frame = frame
                    self._seq += 1
                self._cond.notify_all()
            if not ok:
                break

    def read_latest(self, last_seq: int, timeout: float = 1.0) -> tuple[bool, int, Optional[np.ndarray]]:
        with self._cond:
            if not self._stopped and self._seq == last_seq and self._ok:
                self._cond.wait(timeout=timeout)
            return self._ok, self._seq, self._frame

    def release(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self._cap.release()


def _next_mode(current_mode: str) -> str:
    try:
        idx = LED_MODES.index(current_mode)
    except ValueError:
        return LED_MODES[0]
    return LED_MODES[(idx + 1) % len(LED_MODES)]


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    cfg = load_config(args.config)

    camera_idx = cfg.camera_index if args.camera is None else args.camera
    baudrate = cfg.baudrate if args.baud is None else args.baud
    stable_frames = cfg.stable_frames if args.stable_frames is None else args.stable_frames
    enable_gestures = False if args.no_gestures else cfg.enable_gesture_commands

    raw_cap = open_camera(camera_idx)
    if raw_cap is None:
        print(f"[ERROR] Unable to open webcam index {camera_idx}.", file=sys.stderr)
        print("        Check that your camera is connected and not used by another app.", file=sys.stderr)
        return 1

    cam = LatestFrameCamera(raw_cap)
    detector = HandDetector(
        model_path=DEFAULT_MODEL_PATH,
        stable_frames=stable_frames,
        min_palm_ratio=cfg.min_palm_ratio,
        grace_hold_sec=cfg.grace_hold_sec,
        enable_gesture_commands=enable_gestures,
    )
    bridge = SerialBridge(
        port=args.port,
        baudrate=baudrate,
        heartbeat_sec=cfg.heartbeat_sec,
        initial_mode=cfg.default_mode,
        initial_brightness=cfg.default_brightness,
    )
    hud = HudRenderer(
        show_fps=cfg.hud.show_fps,
        show_skeleton=cfg.hud.show_skeleton,
        show_debug=cfg.hud.show_debug,
    )

    if bridge.is_connected:
        print(f"[INFO] Arduino detected on {bridge.port_name}")
    else:
        print("[INFO] No Arduino board detected — running in Simulation Mode.")
        print("       Plug in Arduino Uno anytime to auto-connect.")

    is_fullscreen = False

    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, 1280, 720)
        last_seq = 0

        while True:
            ok, seq, raw_frame = cam.read_latest(last_seq)
            if not ok:
                print("[WARN] Failed to read frame from webcam.", file=sys.stderr)
                break
            if raw_frame is None or seq == last_seq:
                continue
            last_seq = seq

            mirrored = cv2.flip(raw_frame, 1)
            canvas_frame = fit_frame_to_canvas(mirrored, 1280, 720)

            detection = detector.process(canvas_frame)

            if detection.gesture_action is not None:
                if detection.gesture_action.cycle_mode:
                    new_mode = _next_mode(bridge.current_mode)
                    bridge.set_mode(new_mode)
                    hud.notify(f"MODE -> {new_mode}")
                if detection.gesture_action.brightness is not None:
                    bridge.set_brightness(detection.gesture_action.brightness)

            bridge.poll()
            bridge.send_count(detection.stable_total)

            hud_frame = hud.render(
                mirrored_frame=canvas_frame,
                detection=detection,
                arduino_connected=bridge.is_connected,
                arduino_ready=bridge.is_ready,
                port_name=bridge.port_name,
                serial_error=bridge.last_error,
                led_mode=bridge.current_mode,
                brightness=bridge.current_brightness,
                gesture_commands_enabled=detector.gesture_commands_enabled,
                watchdog_tripped=bridge.watchdog_tripped,
            )

            cv2.imshow(WINDOW_TITLE, hud_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            if key in (ord("t"), ord("T")):
                hud.trigger_test_animation()
                bridge.send_test()
                hud.notify("TEST SWEEP")
            elif key in (ord("m"), ord("M")):
                new_mode = _next_mode(bridge.current_mode)
                bridge.set_mode(new_mode)
                hud.notify(f"MODE -> {new_mode}")
            elif key in (ord("+"), ord("="), ord("]")):
                next_brt = min(255, bridge.current_brightness + 25)
                bridge.set_brightness(next_brt)
                hud.notify(f"BRIGHTNESS: {int(round(next_brt / 255 * 100))}%")
            elif key in (ord("-"), ord("_"), ord("[")):
                next_brt = max(25, bridge.current_brightness - 25)
                bridge.set_brightness(next_brt)
                hud.notify(f"BRIGHTNESS: {int(round(next_brt / 255 * 100))}%")
            elif key in (ord("s"), ord("S")):
                hud.show_skeleton = not hud.show_skeleton
                hud.notify(f"SKELETON: {'ON' if hud.show_skeleton else 'OFF'}")
            elif key in (ord("d"), ord("D")):
                hud.show_debug = not hud.show_debug
                hud.notify(f"DEBUG HUD: {'ON' if hud.show_debug else 'OFF'}")
            elif key in (ord("g"), ord("G")):
                next_state = not detector.gesture_commands_enabled
                detector.set_gesture_commands_enabled(next_state)
                hud.notify(f"GESTURE COMMANDS: {'ON' if next_state else 'OFF'}")
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, prop)

            # Allow closing cleanly via the window's X button
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
        detector.close()
        cam.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
