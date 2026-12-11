@echo off
rem Opens Fuke's web screen for checking and sending sheets to the EDI (http://127.0.0.1:8080).
chcp 65001 >nul
set PYTHONUTF8=1
set UV_PYTHON=3.14
cd /d "%~dp0..\..\automation-harness"
start "" http://127.0.0.1:8080
uv run --extra ui python -c "from harness.cli import app; app()" ui
pause
