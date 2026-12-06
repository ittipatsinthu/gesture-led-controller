"""Virtual PTY loopback tests for SerialBridge handshake, mode/brightness, watchdog, and scoring."""

from __future__ import annotations

import os
import pty
import select
import time
import unittest
from types import SimpleNamespace

from src.serial_bridge import SerialBridge, score_serial_port


def read_pty_nonblocking(master_fd: int, timeout: float = 0.25) -> str:
    """Drain available bytes from the virtual Arduino PTY side."""
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r, _, _ = select.select([master_fd], [], [], 0.03)
        if not r:
            if chunks:
                break
            continue
        data = os.read(master_fd, 256)
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks).decode("ascii", errors="ignore")


class SerialBridgePtyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.master_fd, self.slave_fd = pty.openpty()
        self.slave_path = os.ttyname(self.slave_fd)

    def tearDown(self) -> None:
        for fd in (self.slave_fd, self.master_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    def test_ready_handshake_send_test_heartbeat_and_close(self) -> None:
        bridge = SerialBridge(
            port=self.slave_path,
            warmup_sec=5.0,  # Long fallback proves READY banner unblocks immediately
            heartbeat_sec=0.15,
        )
        try:
            self.assertTrue(bridge.is_connected)
            self.assertFalse(bridge.is_ready)

            # Simulate Arduino Uno emitting startup READY banner
            os.write(self.master_fd, b"READY:GESTURE_LED_UNO\n")
            time.sleep(0.05)
            bridge.poll()
            self.assertTrue(bridge.is_ready)

            # Send count 7
            bridge.send_count(7)
            self.assertEqual(read_pty_nonblocking(self.master_fd), "7\n")

            # Heartbeat re-syncs current count after heartbeat_sec
            time.sleep(0.18)
            bridge.poll()
            self.assertEqual(read_pty_nonblocking(self.master_fd), "7\n")

            # Trigger [T] test sweep and ensure immediate poll does NOT cancel it
            self.assertTrue(bridge.send_test())
            self.assertEqual(read_pty_nonblocking(self.master_fd), "T\n")
            bridge.poll()
            bridge.send_count(7)
            self.assertEqual(read_pty_nonblocking(self.master_fd, timeout=0.08), "")

            # Changing finger count mid-sweep overrides immediately
            bridge.send_count(10)
            self.assertEqual(read_pty_nonblocking(self.master_fd), "10\n")
        finally:
            bridge.close()

        # Closing bridge must send "0\n" to turn off all LEDs
        self.assertEqual(read_pty_nonblocking(self.master_fd), "0\n")

    def test_fallback_warmup_when_no_ready_banner(self) -> None:
        bridge = SerialBridge(
            port=self.slave_path,
            warmup_sec=0.15,
            heartbeat_sec=0.0,
        )
        try:
            self.assertTrue(bridge.is_connected)
            self.assertFalse(bridge.is_ready)

            bridge.send_count(4)
            self.assertEqual(read_pty_nonblocking(self.master_fd, timeout=0.06), "")

            time.sleep(0.18)
            bridge.poll()
            self.assertTrue(bridge.is_ready)
            self.assertEqual(read_pty_nonblocking(self.master_fd), "4\n")
        finally:
            bridge.close()

    def test_mode_brightness_and_watchdog_banner(self) -> None:
        bridge = SerialBridge(
            port=self.slave_path,
            warmup_sec=5.0,
            heartbeat_sec=0.0,
        )
        try:
            os.write(self.master_fd, b"READY:GESTURE_LED_UNO\n")
            time.sleep(0.05)
            bridge.poll()

            self.assertTrue(bridge.set_mode("WAVE"))
            self.assertEqual(read_pty_nonblocking(self.master_fd), "M:WAVE\n")

            self.assertTrue(bridge.set_brightness(128))
            self.assertEqual(read_pty_nonblocking(self.master_fd), "B:128\n")

            with self.assertRaises(ValueError):
                bridge.set_mode("UNKNOWN")

            # Simulate Arduino watchdog alert
            os.write(self.master_fd, b"WARN:WATCHDOG_OFF\n")
            time.sleep(0.05)
            bridge.poll()
            self.assertTrue(bridge.watchdog_tripped)

            # Subsequent ACK clears watchdog_tripped
            os.write(self.master_fd, b"OK:MODE:WAVE\n")
            time.sleep(0.05)
            bridge.poll()
            self.assertFalse(bridge.watchdog_tripped)
            self.assertEqual(bridge.last_ack, "OK:MODE:WAVE")
        finally:
            bridge.close()

    def test_score_serial_port_prioritizes_arduino_and_penalizes_ttys(self) -> None:
        uno = SimpleNamespace(device="/dev/ttyACM0", vid=0x2341, description="Arduino Uno", manufacturer="Arduino LLC")
        ch340 = SimpleNamespace(device="/dev/ttyUSB0", vid=0x1A86, description="USB2.0-Serial", manufacturer="")
        legacy = SimpleNamespace(device="/dev/ttyS0", vid=None, description="", manufacturer="")

        self.assertGreater(score_serial_port(uno), score_serial_port(ch340))
        self.assertGreater(score_serial_port(ch340), 0)
        self.assertLess(score_serial_port(legacy), 0)


if __name__ == "__main__":
    unittest.main()
