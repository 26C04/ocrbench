@echo off
rem One-button demo, step 1: read the newest photo in the Camera Roll with A3G.
chcp 65001 >nul
set PYTHONUTF8=1
set UV_PYTHON=3.14
set "ROLL=%USERPROFILE%\Pictures\Camera Roll"
if not exist "%ROLL%" set "ROLL=%USERPROFILE%\OneDrive\Pictures\Camera Roll"
cd /d "%~dp0.."
uv run python -m scripts.demo_read --folder "%ROLL%"
echo.
pause
