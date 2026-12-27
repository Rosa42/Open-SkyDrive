@echo off
setlocal
cd /d "%~dp0" || goto failed
if not exist ".venv\Scripts\pythonw.exe" goto failed
if not exist "scripts\pill.py" goto failed
start "" ".venv\Scripts\pythonw.exe" "scripts\pill.py"
if errorlevel 1 goto failed
exit /b 0
:failed
echo Freefall launch failed. Check .venv\Scripts\pythonw.exe and scripts\pill.py
>>"%~dp0Freefall-Pill.log" echo %date% %time% Launcher failed: check pythonw.exe and scripts\pill.py
pause
exit /b 1
