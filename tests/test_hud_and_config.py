"""Unit tests for configuration loader and HUD rendering/LED simulation logic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import AppConfig, load_config
from src.hand_detector import DetectionResult, GestureAction, HandInfo
from src.hud_ui import (
    HudRenderer,
    _compute_led_states,
    fit_frame_to_canvas,
    format_serial_error_hint,
)


class ConfigAndHudTests(unittest.TestCase):
    def test_load_config_defaults_and_overrides(self) -> None:
        default_cfg = load_config(Path("/nonexistent/config.json"))
        self.assertEqual(default_cfg, AppConfig())

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "camera_index": 2,
                        "stable_frames": 4,
                        "default_mode": "binary",
                        "default_brightness": 180,
                        "hud": {"show_fps": False, "show_debug": True},
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.camera_index, 2)
            self.assertEqual(loaded.stable_frames, 4)
            self.assertEqual(loaded.default_mode, "BINARY")
            self.assertEqual(loaded.default_brightness, 180)
            self.assertFalse(loaded.hud.show_fps)
            self.assertTrue(loaded.hud.show_debug)

            # Corrupted JSON falls back cleanly
            cfg_path.write_text("{bad json", encoding="utf-8")
            fallback = load_config(cfg_path)
            self.assertEqual(fallback, AppConfig())

    def test_fit_frame_to_canvas_aspect_ratios(self) -> None:
        hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIs(fit_frame_to_canvas(hd), hd)

        sd_4_3 = np.zeros((480, 640, 3), dtype=np.uint8)
        out_4_3 = fit_frame_to_canvas(sd_4_3, 1280, 720)
        self.assertEqual(out_4_3.shape, (720, 1280, 3))

        ultrawide = np.zeros((500, 1500, 3), dtype=np.uint8)
        out_uw = fit_frame_to_canvas(ultrawide, 1280, 720)
        self.assertEqual(out_uw.shape, (720, 1280, 3))

    def test_compute_led_states_all_modes(self) -> None:
        levels, label, _ = _compute_led_states(4, now=1.0, test_started_at=None, mode="COUNT", brightness=255)
        self.assertEqual(label, "ACTIVE")
        self.assertEqual(sum(1 for v in levels if v > 0.5), 4)

        levels_bin, label_bin, _ = _compute_led_states(5, now=1.0, test_started_at=None, mode="BINARY", brightness=255)
        self.assertEqual(label_bin, "BINARY")
        # 5 in binary (0101) -> LED 8 (index 7) and LED 10 (index 9) ON
        expected = [0.0] * 10
        expected[7] = 1.0
        expected[9] = 1.0
        self.assertEqual(levels_bin, expected)

        levels_wave, label_wave, _ = _compute_led_states(6, now=1.0, test_started_at=None, mode="WAVE", brightness=255)
        self.assertEqual(label_wave, "WAVE")
        self.assertEqual(sum(1 for v in levels_wave if v > 0), 1)

        levels_breath, label_breath, _ = _compute_led_states(3, now=1.0, test_started_at=None, mode="BREATH", brightness=128)
        self.assertEqual(label_breath, "BREATH")
        self.assertTrue(all(v > 0 for v in levels_breath[:3]))
        self.assertTrue(all(v == 0 for v in levels_breath[3:]))

        levels_test, label_test, _ = _compute_led_states(0, now=1.05, test_started_at=1.0, mode="COUNT", brightness=255)
        self.assertEqual(label_test, "TEST SWEEP")
        self.assertEqual(sum(1 for v in levels_test if v > 0.5), 1)

    def test_format_serial_error_hint(self) -> None:
        self.assertIn("dialout", format_serial_error_hint("Permission denied: '/dev/ttyACM0'"))
        self.assertIn("busy", format_serial_error_hint("Device or resource busy"))
        self.assertEqual(format_serial_error_hint(None), "")

    def test_hud_renderer_smoke_with_hands_and_debug(self) -> None:
        renderer = HudRenderer(show_fps=True, show_skeleton=True, show_debug=True)
        renderer.notify("MODE -> WAVE")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pts = [(300 + i * 2, 300 - i * 3) for i in range(21)]
        detection = DetectionResult(
            hands=[HandInfo(side="R", landmarks_px=pts, extended=(True, True, False, False, False), count=2)],
            left_count=0,
            right_count=2,
            raw_total=2,
            stable_total=2,
            max_palm_px=95.0,
            gesture_action=GestureAction(active_gesture="PINCH BRIGHTNESS 80%"),
        )
        out = renderer.render(
            mirrored_frame=frame,
            detection=detection,
            arduino_connected=False,
            arduino_ready=False,
            port_name=None,
            serial_error="Device or resource busy",
            led_mode="WAVE",
            brightness=200,
        )
        self.assertEqual(out.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
