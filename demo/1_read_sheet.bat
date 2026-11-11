@echo off
rem One-button demo, step 1: read the newest photo in C:\incoming\demo with A3G.
chcp 65001 >nul
set PYTHONUTF8=1
set UV_PYTHON=3.14
cd /d "%~dp0.."
uv run python -m scripts.demo_read
echo.
pause
