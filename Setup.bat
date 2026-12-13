@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto install
echo Looking for 64-bit Python 3.14...
python -c "import sys, tkinter; sys.exit(sys.version_info[:2] != (3,14) or sys.maxsize < 2**32)" 2>nul
if not errorlevel 1 (
    python -m venv .venv
    if errorlevel 1 goto failed
    goto install
)
py -3.14 -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -I install.py
if errorlevel 1 goto failed
echo Setup complete. Open Run.bat to start HybridVision.
if not "%~1"=="auto" pause
exit /b 0
:failed
echo Setup failed. Check the error above and your internet connection.
echo Requires 64-bit Python 3.14 with Tkinter from https://www.python.org/downloads/windows/
echo Enable Add Python to PATH during installation.
pause
exit /b 1
