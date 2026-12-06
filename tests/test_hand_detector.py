"""Unit tests for two-hand finger counting, gesture commands, background filtering, and Grace Hold."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.hand_detector import (
    HandDetector,
    HandInfo,
    count_extended_fingers,
    palm_size_px,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def make_hand_landmarks(
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    x_offset: int = 0,
    y_offset: int = 0,
    scale: float = 1.0,
) -> list[tuple[int, int]]:
    """Construct synthetic 21-point hand landmarks in pixel space."""
    def pt(x: int, y: int) -> tuple[int, int]:
        return (int(x * scale) + x_offset, int(y * scale) + y_offset)

    pts = [pt(300, 400)] * 21
    pts[0] = pt(300, 400)
    pts[5] = pt(260, 280)
    pts[9] = pt(300, 275)
    pts[13] = pt(340, 280)
    pts[17] = pt(380, 295)

    pts[1], pts[2] = pt(240, 360), pt(220, 320)
    if thumb:
        pts[3], pts[4] = pt(190, 290), pt(160, 260)
    else:
        pts[3], pts[4] = pt(245, 300), pt(265, 290)

    specs = [
        (index, 6, 7, 8, 260),
        (middle, 10, 11, 12, 300),
        (ring, 14, 15, 16, 340),
        (pinky, 18, 19, 20, 380),
    ]
    for is_up, pip, dip, tip, x in specs:
        if is_up:
            pts[pip], pts[dip], pts[tip] = pt(x, 220), pt(x, 180), pt(x, 140)
        else:
            pts[pip], pts[dip], pts[tip] = pt(x, 260), pt(x, 300), pt(x, 330)
    return pts


class HandDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = HandDetector(
            model_path=MODEL_PATH,
            stable_frames=2,
            min_palm_ratio=0.055,
            grace_hold_sec=0.25,
            enable_gesture_commands=True,
            load_model=False,
        )

    def tearDown(self) -> None:
        self.detector.close()

    def test_single_hand_counts_0_to_5(self) -> None:
        cases = [
            (False, False, False, False, False, 0),
            (True, False, False, False, False, 1),
            (False, True, False, False, False, 1),
            (False, True, True, False, False, 2),
            (True, True, True, False, False, 3),
            (False, True, True, True, True, 4),
            (True, True, True, True, True, 5),
        ]
        for t, i, m, r, p, expected in cases:
            ext = count_extended_fingers(make_hand_landmarks(t, i, m, r, p))
            self.assertEqual(sum(1 for v in ext if v), expected)

    def test_bent_thumb_rejected_by_angle_check(self) -> None:
        # Thumb tip folds sharply inward toward palm even if far from index MCP
        lms = make_hand_landmarks(thumb=True, index=True)
        lms[3] = (190, 290)
        lms[4] = (235, 340)  # Bent back toward wrist/palm
        ext = count_extended_fingers(lms)
        self.assertFalse(ext[0])
        self.assertTrue(ext[1])

    def test_no_hand_grace_hold_and_immediate_fist_reset(self) -> None:
        lms_left = make_hand_landmarks(True, True, True, False, False, x_offset=0)
        lms_right = make_hand_landmarks(False, True, True, True, True, x_offset=400)
        candidates = [
            (palm_size_px(lms_left), HandInfo("L", lms_left, (True, True, True, False, False), 3)),
            (palm_size_px(lms_right), HandInfo("R", lms_right, (False, True, True, True, True), 4)),
        ]

        # 2 consistent frames commit stable_total = 7
        self.detector.aggregate_hands(candidates, now=1.00)
        res = self.detector.aggregate_hands(candidates, now=1.03)
        self.assertEqual(res.stable_total, 7)

        # Brief dropout (< 250ms) holds 7 without flickering to 0
        res_hold = self.detector.aggregate_hands([], now=1.15)
        self.assertEqual(res_hold.stable_total, 7)
        self.assertEqual(res_hold.left_count, 3)
        self.assertEqual(res_hold.right_count, 4)

        # Prolonged no-hand (>= 250ms) resets to 0
        res_expired = self.detector.aggregate_hands([], now=1.30)
        self.assertEqual(res_expired.stable_total, 0)
        self.assertEqual(res_expired.left_count, 0)
        self.assertEqual(res_expired.right_count, 0)

        # Re-establish 5, then show visible fist (0 fingers) -> drops immediately after 2 frames
        lms_open = make_hand_landmarks(True, True, True, True, True)
        open_c = [(palm_size_px(lms_open), HandInfo("L", lms_open, (True, True, True, True, True), 5))]
        self.detector.aggregate_hands(open_c, now=2.00)
        self.assertEqual(self.detector.aggregate_hands(open_c, now=2.03).stable_total, 5)

        lms_fist = make_hand_landmarks()
        fist_c = [(palm_size_px(lms_fist), HandInfo("L", lms_fist, (False, False, False, False, False), 0))]
        self.detector.aggregate_hands(fist_c, now=2.06)
        res_fist = self.detector.aggregate_hands(fist_c, now=2.09)
        self.assertEqual(res_fist.stable_total, 0)

    def test_selects_two_largest_foreground_hands(self) -> None:
        fg_left = make_hand_landmarks(False, True, True, False, False, x_offset=0, scale=1.0)
        fg_right = make_hand_landmarks(False, True, True, True, False, x_offset=500, scale=1.0)
        bg_tiny = make_hand_landmarks(True, True, True, True, True, x_offset=250, scale=0.25)

        candidates = [
            (palm_size_px(fg_left), HandInfo("L", fg_left, (False, True, True, False, False), 2)),
            (palm_size_px(bg_tiny), HandInfo("R", bg_tiny, (True, True, True, True, True), 5)),
            (palm_size_px(fg_right), HandInfo("R", fg_right, (False, True, True, True, False), 3)),
        ]
        self.detector.aggregate_hands(candidates, now=1.00)
        res = self.detector.aggregate_hands(candidates, now=1.03)
        self.assertEqual(len(res.hands), 2)
        self.assertEqual(res.stable_total, 5)

    def test_rock_gesture_triggers_mode_cycle_after_hold(self) -> None:
        rock_lms = make_hand_landmarks(False, True, False, False, True)
        cand = [(palm_size_px(rock_lms), HandInfo("R", rock_lms, (False, True, False, False, True), 2))]

        res1 = self.detector.aggregate_hands(cand, now=10.0)
        self.assertIsNotNone(res1.gesture_action)
        self.assertFalse(res1.gesture_action.cycle_mode)

        res2 = self.detector.aggregate_hands(cand, now=10.60)
        self.assertIsNotNone(res2.gesture_action)
        self.assertTrue(res2.gesture_action.cycle_mode)

        # Immediate follow-up stays in cooldown
        res3 = self.detector.aggregate_hands(cand, now=10.80)
        self.assertFalse(res3.gesture_action.cycle_mode)

    def test_ok_pinch_gesture_controls_brightness(self) -> None:
        high_lms = make_hand_landmarks(False, False, True, True, True, y_offset=-120)
        high_lms[4] = (260, 140)
        high_lms[8] = (265, 142)

        low_lms = make_hand_landmarks(False, False, True, True, True, y_offset=220)
        low_lms[4] = (260, 480)
        low_lms[8] = (265, 482)

        high_res = self.detector.aggregate_hands(
            [(palm_size_px(high_lms), HandInfo("R", high_lms, (False, False, True, True, True), 3))],
            now=1.0,
            frame_height=720,
        )
        low_res = self.detector.aggregate_hands(
            [(palm_size_px(low_lms), HandInfo("R", low_lms, (False, False, True, True, True), 3))],
            now=1.1,
            frame_height=720,
        )

        self.assertIsNotNone(high_res.gesture_action.brightness)
        self.assertIsNotNone(low_res.gesture_action.brightness)
        self.assertGreater(high_res.gesture_action.brightness, low_res.gesture_action.brightness)


if __name__ == "__main__":
    unittest.main()
