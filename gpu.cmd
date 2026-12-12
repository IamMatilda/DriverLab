@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: --no-deps --target ".venv\dml" --upgrade onnxruntime-directml==1.22.0
if errorlevel 1 (
  echo GPU installation failed. CPU mode is still available.
  pause
  exit /b 1
)
echo Restart DriverLab to activate DirectML.
pause
