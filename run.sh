#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 is not installed. Please install Python 3.10+ first:"
  echo "        sudo apt update && sudo apt install -y python3 python3-venv"
  exit 1
fi

VENV_DIR="$PROJECT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

# Recreate .venv automatically if missing or copied from another machine with invalid paths
if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -c "import sys" >/dev/null 2>&1; then
  echo "[SETUP] Creating Python virtual environment in .venv ..."
  rm -rf "$VENV_DIR"
  python3 -m venv "$VENV_DIR"
  "$VENV_PY" -m pip install --upgrade pip
fi

# Install dependencies on first run (skipped on subsequent runs)
if ! "$VENV_PY" -c "import cv2, mediapipe, serial" >/dev/null 2>&1; then
  echo "[SETUP] Installing required packages (opencv-python, mediapipe, pyserial)..."
  "$VENV_PY" -m pip install -r "$PROJECT_DIR/requirements.txt"
fi

# Helpful serial port permission check on Linux
if [ "$(uname -s)" = "Linux" ]; then
  if ! id -nG "$USER" | grep -qw "dialout"; then
    echo "[NOTE] User '$USER' is not in the 'dialout' group."
    echo "       If Arduino fails to connect, run: sudo usermod -aG dialout $USER"
    echo "       Then log out and log back in."
  fi
fi

echo "[START] Launching Gesture LED Controller..."
exec "$VENV_PY" -m src.main "$@"
