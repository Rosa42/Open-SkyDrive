@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
chcp 65001 >nul
.venv\Scripts\python.exe scripts\local_llama.py start
if errorlevel 1 (
    pause
    exit /b 1
)
