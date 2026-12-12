@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  if exist "%LocalAppData%\Programs\Python\Python310\python.exe" (
    "%LocalAppData%\Programs\Python\Python310\python.exe" -m venv .venv
  ) else (
    py -3.10 -m venv .venv
  )
)
if not exist .venv\Scripts\python.exe goto fail
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto fail
powershell.exe -NoProfile -File "%~dp0weights.ps1"
if errorlevel 1 goto fail
echo Ready. Double click start.cmd
pause
exit /b 0
:fail
echo Check Python 3.10 x64 and the network connection.
pause
exit /b 1
