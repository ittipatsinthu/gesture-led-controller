"""Configuration loader and typed defaults for Gesture LED Controller."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

LED_MODES: tuple[str, ...] = ("COUNT", "WAVE", "BREATH", "BINARY")


@dataclass(frozen=True)
class HudConfig:
    """Display and overlay preferences for the HUD renderer."""

    show_fps: bool = True
    show_skeleton: bool = True
    show_debug: bool = False


@dataclass(frozen=True)
class AppConfig:
    """Application-wide runtime configuration."""

    camera_index: int = 0
    baudrate: int = 115200
    stable_frames: int = 2
    min_palm_ratio: float = 0.055
    grace_hold_sec: float = 0.25
    heartbeat_sec: float = 1.0
    enable_gesture_commands: bool = True
    default_mode: str = "COUNT"
    default_brightness: int = 255
    hud: HudConfig = field(default_factory=HudConfig)


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load configuration from JSON file, falling back safely to defaults."""
    if path is None or not path.is_file():
        return AppConfig()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            logger.warning("Config file %s does not contain a JSON object; using defaults.", path)
            return AppConfig()
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read config %s (%s); using defaults.", path, exc)
        return AppConfig()

    hud_raw = raw.get("hud") if isinstance(raw.get("hud"), dict) else {}
    hud = HudConfig(
        show_fps=bool(hud_raw.get("show_fps", True)),
        show_skeleton=bool(hud_raw.get("show_skeleton", True)),
        show_debug=bool(hud_raw.get("show_debug", False)),
    )

    mode_raw = str(raw.get("default_mode", "COUNT")).strip().upper()
    default_mode = mode_raw if mode_raw in LED_MODES else "COUNT"

    return AppConfig(
        camera_index=_clamp_int(raw.get("camera_index"), 0, 0, 16),
        baudrate=_clamp_int(raw.get("baudrate"), 115200, 9600, 2000000),
        stable_frames=_clamp_int(raw.get("stable_frames"), 2, 1, 15),
        min_palm_ratio=_clamp_float(raw.get("min_palm_ratio"), 0.055, 0.01, 0.4),
        grace_hold_sec=_clamp_float(raw.get("grace_hold_sec"), 0.25, 0.0, 2.0),
        heartbeat_sec=_clamp_float(raw.get("heartbeat_sec"), 1.0, 0.0, 10.0),
        enable_gesture_commands=bool(raw.get("enable_gesture_commands", True)),
        default_mode=default_mode,
        default_brightness=_clamp_int(raw.get("default_brightness"), 255, 0, 255),
        hud=hud,
    )
