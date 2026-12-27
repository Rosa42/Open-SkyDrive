@echo off
setlocal
set "folder=%LOCALAPPDATA%\Freefall\OpenSkyDrive\diagnostics"
if exist "%folder%\" (
    start "" explorer.exe "%folder%"
) else (
    echo No diagnostics yet. Run a Freefall task first.
    pause
)
