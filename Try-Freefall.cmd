@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" scripts\opencode_go.py
pause
