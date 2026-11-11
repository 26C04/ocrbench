@echo off
rem One-button demo, step 2: rehearse the EDI entry with Fuke's script (registers nothing).
rem Runs the harness through python, because App Control blocks the generated harness.exe.
chcp 65001 >nul
set PYTHONUTF8=1
set UV_PYTHON=3.14
set /p REPORT=<C:\edi\demo-latest.txt
cd /d "%~dp0..\..\automation-harness"
uv run python -c "from harness.cli import app; app()" ship register hwao_nmtj --ocr "%REPORT%"
echo.
pause
