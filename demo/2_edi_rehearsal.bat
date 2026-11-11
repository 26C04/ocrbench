@echo off
rem One-button demo, step 2: rehearse the EDI entry with Fuke's script (registers nothing).
chcp 65001 >nul
set PYTHONUTF8=1
set UV_PYTHON=3.14
set /p REPORT=<C:\edi\demo-latest.txt
cd /d "%~dp0..\..\automation-harness"
uv run harness ship register hwao_nmtj --ocr "%REPORT%"
echo.
pause
