@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0weights.ps1" -Extra
if errorlevel 1 (
  echo Model setup failed. Check the connection and retry.
  pause
  exit /b 1
)
echo Ready. Reload the DriverLab page.
pause
