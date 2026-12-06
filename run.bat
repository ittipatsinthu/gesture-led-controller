@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 is not installed or not in PATH.
    echo         Download Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [SETUP] Creating Python virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    "%VENV_PY%" -m pip install --upgrade pip
)

"%VENV_PY%" -c "import cv2, mediapipe, serial" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Installing required packages ^(opencv-python, mediapipe, pyserial^)...
    "%VENV_PY%" -m pip install -r requirements.txt
)

echo [START] Launching Gesture LED Controller...
"%VENV_PY%" -m src.main %*
