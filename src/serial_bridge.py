"""Cross-platform USB Serial bridge with auto-detection, mode/brightness sync, and Simulation Mode."""

from __future__ import annotations

import logging
import time
from typing import Optional

import serial
from serial.tools import list_ports

from .config import LED_MODES

logger = logging.getLogger(__name__)

# Common USB-Serial VIDs used by genuine Arduino and clone boards (CH340, FTDI, CP210x)
GENUINE_ARDUINO_VIDS = {0x2341, 0x2A03}
ARDUINO_VIDS = GENUINE_ARDUINO_VIDS | {0x1A86, 0x0403, 0x10C4}
PORT_KEYWORDS = ("arduino", "ch340", "usb serial", "usb2.0-serial", "ttyacm", "ttyusb", "usbmodem")


def score_serial_port(port) -> int:
    """Compute likelihood score that a pyserial ListPortInfo represents an Arduino board."""
    score = 0
    dev = port.device or ""
    dev_lower = dev.lower()
    desc_lower = f"{port.description or ''} {port.manufacturer or ''}".lower()

    vid = getattr(port, "vid", None)
    if vid in GENUINE_ARDUINO_VIDS:
        score += 12
    elif vid in ARDUINO_VIDS:
        score += 10
    if any(k in desc_lower for k in PORT_KEYWORDS):
        score += 5
    if any(k in dev_lower for k in ("ttyacm", "ttyusb", "cu.usb", "com")):
        score += 3
    if "ttyS" in dev:
        score -= 10
    return score


def find_arduino_port() -> Optional[str]:
    """Return the most likely Arduino Uno serial port across Linux, macOS, and Windows."""
    ports = list(list_ports.comports())
    if not ports:
        return None

    scored = [(score_serial_port(p), p.device) for p in ports]
    scored = [(s, dev) for s, dev in scored if s > 0 and dev]
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


class SerialBridge:
    """Manages non-blocking Arduino serial connection with graceful Simulation Mode."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        warmup_sec: float = 2.0,
        reconnect_interval_sec: float = 2.5,
        heartbeat_sec: float = 1.0,
        initial_mode: str = "COUNT",
        initial_brightness: int = 255,
    ) -> None:
        self._preferred_port = port
        self._baudrate = baudrate
        self._warmup_sec = warmup_sec
        self._reconnect_interval_sec = reconnect_interval_sec
        self._heartbeat_sec = heartbeat_sec

        norm_mode = initial_mode.strip().upper()
        self._desired_mode: str = norm_mode if norm_mode in LED_MODES else "COUNT"
        self._desired_brightness: int = max(0, min(255, int(initial_brightness)))
        self._sent_mode: Optional[str] = "COUNT" if self._desired_mode == "COUNT" else None
        self._sent_brightness: Optional[int] = 255 if self._desired_brightness == 255 else None
        self._last_brightness_tx_at: float = 0.0

        self._ser: Optional[serial.Serial] = None
        self._port_name: Optional[str] = None
        self._connected_at: float = 0.0
        self._handshake_ready: bool = False
        self._rx_buf: bytearray = bytearray()
        self._last_probe_at: float = 0.0
        self._last_sent_count: Optional[int] = None
        self._pending_count: Optional[int] = None
        self._last_tx_at: float = 0.0
        self._test_suppress_until: float = 0.0
        self.last_error: Optional[str] = None
        self.last_ack: Optional[str] = None
        self.watchdog_tripped: bool = False

        self.try_connect(force=True)

    @property
    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    @property
    def port_name(self) -> Optional[str]:
        return self._port_name if self.is_connected else None

    @property
    def is_ready(self) -> bool:
        if not self.is_connected:
            return False
        if self._handshake_ready:
            return True
        return (time.monotonic() - self._connected_at) >= self._warmup_sec

    @property
    def current_mode(self) -> str:
        return self._desired_mode

    @property
    def current_brightness(self) -> int:
        return self._desired_brightness

    def try_connect(self, force: bool = False) -> bool:
        """Attempt to open the Arduino serial port if disconnected."""
        if self.is_connected:
            return True

        now = time.monotonic()
        if not force and (now - self._last_probe_at) < self._reconnect_interval_sec:
            return False
        self._last_probe_at = now

        target = self._preferred_port or find_arduino_port()
        if not target:
            return False

        try:
            self._ser = serial.Serial(target, self._baudrate, timeout=0.0, write_timeout=0.2)
            self._port_name = target
            self._connected_at = time.monotonic()
            self._handshake_ready = False
            self._rx_buf.clear()
            self._last_sent_count = None
            self._sent_mode = "COUNT" if self._desired_mode == "COUNT" else None
            self._sent_brightness = 255 if self._desired_brightness == 255 else None
            self._last_tx_at = 0.0
            self._test_suppress_until = 0.0
            self.last_error = None
            self.watchdog_tripped = False
            logger.info("Serial connected to %s", target)
            return True
        except (serial.SerialException, OSError) as exc:
            self.last_error = str(exc)
            self._ser = None
            self._port_name = None
            return False

    def _read_incoming(self) -> None:
        """Read available serial bytes non-blockingly and handle Arduino responses."""
        if not self._ser or not self._ser.is_open:
            return
        try:
            waiting = self._ser.in_waiting
            if waiting <= 0:
                return
            chunk = self._ser.read(waiting)
        except (serial.SerialException, OSError) as exc:
            self.last_error = str(exc)
            self._drop_connection()
            return

        if not chunk:
            return
        self._rx_buf.extend(chunk)
        while b"\n" in self._rx_buf:
            raw_line, _, rest = self._rx_buf.partition(b"\n")
            self._rx_buf = bytearray(rest)
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("READY"):
                self._handshake_ready = True
                self.watchdog_tripped = False
            elif line.startswith("OK:"):
                self.last_ack = line
                self.watchdog_tripped = False
            elif line.startswith("WARN:WATCHDOG_OFF"):
                self.watchdog_tripped = True
                self._last_sent_count = None
                logger.warning("Arduino watchdog triggered due to host silence.")

    def _flush_mode_and_brightness(self) -> None:
        if not self.is_ready:
            return
        if self._sent_mode != self._desired_mode:
            if self._write_line(f"M:{self._desired_mode}"):
                self._sent_mode = self._desired_mode
        if self._sent_brightness != self._desired_brightness:
            now = time.monotonic()
            diff = abs(self._desired_brightness - (self._sent_brightness if self._sent_brightness is not None else 255))
            if self._desired_brightness in (0, 255) or diff >= 4 or (now - self._last_brightness_tx_at) >= 0.08:
                if self._write_line(f"B:{self._desired_brightness}"):
                    self._sent_brightness = self._desired_brightness
                    self._last_brightness_tx_at = now

    def poll(self) -> None:
        """Poll serial RX/reconnect and keep hardware synced via change + heartbeat."""
        if not self.is_connected:
            self.try_connect(force=False)
            return

        self._read_incoming()
        if not self.is_ready:
            return

        self._flush_mode_and_brightness()
        if self._pending_count is None:
            return

        now = time.monotonic()
        changed = self._pending_count != self._last_sent_count
        heartbeat_due = (
            self._heartbeat_sec > 0
            and now >= self._test_suppress_until
            and (now - self._last_tx_at) >= self._heartbeat_sec
        )
        if changed or heartbeat_due:
            if self._write_line(str(self._pending_count)):
                self._last_sent_count = self._pending_count

    def send_count(self, count: int) -> None:
        """Queue or send finger count (0..10) to Arduino when value changes."""
        clamped = max(0, min(10, int(count)))
        self._pending_count = clamped

        if not self.is_connected:
            return
        self._read_incoming()
        if not self.is_ready:
            return
        self._flush_mode_and_brightness()
        if clamped == self._last_sent_count:
            return

        self._test_suppress_until = 0.0
        if self._write_line(str(clamped)):
            self._last_sent_count = clamped

    def set_mode(self, mode: str) -> bool:
        """Set display mode (COUNT, WAVE, BREATH, BINARY) and sync to Arduino."""
        norm = mode.strip().upper()
        if norm not in LED_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        self._desired_mode = norm
        if self.is_ready:
            if self._write_line(f"M:{norm}"):
                self._sent_mode = norm
                return True
            return False
        return True

    def set_brightness(self, brightness: int) -> bool:
        """Set master LED brightness (0..255) and sync to Arduino."""
        clamped = max(0, min(255, int(brightness)))
        self._desired_brightness = clamped
        if not self.is_ready:
            return True
        if self._sent_brightness == clamped:
            return True
        now = time.monotonic()
        diff = abs(clamped - (self._sent_brightness if self._sent_brightness is not None else 255))
        if clamped in (0, 255) or diff >= 4 or (now - self._last_brightness_tx_at) >= 0.08:
            if self._write_line(f"B:{clamped}"):
                self._sent_brightness = clamped
                self._last_brightness_tx_at = now
                return True
            return False
        return True

    def send_test(self) -> bool:
        """Trigger the LED sweep test on Arduino without immediate heartbeat interruption."""
        if not self.is_ready:
            return False
        self._test_suppress_until = time.monotonic() + 1.3
        return self._write_line("T")

    def _write_line(self, payload: str) -> bool:
        if not self._ser or not self._ser.is_open:
            return False
        try:
            self._ser.write(f"{payload}\n".encode("ascii"))
            self._last_tx_at = time.monotonic()
            return True
        except (serial.SerialException, OSError) as exc:
            self.last_error = str(exc)
            self._drop_connection()
            return False

    def _drop_connection(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except (serial.SerialException, OSError):
                pass
        self._ser = None
        self._port_name = None
        self._handshake_ready = False
        self._rx_buf.clear()
        self._last_sent_count = None
        self._sent_mode = "COUNT" if self._desired_mode == "COUNT" else None
        self._sent_brightness = 255 if self._desired_brightness == 255 else None

    def close(self) -> None:
        """Turn off all LEDs cleanly and close serial port."""
        if self.is_ready:
            self._write_line("0")
            time.sleep(0.05)
        self._drop_connection()
