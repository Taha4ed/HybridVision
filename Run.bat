@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -I install.py --check
if not errorlevel 1 goto launch
:setup
call Setup.bat auto
if errorlevel 1 exit /b 1
:launch
".venv\Scripts\python.exe" hybridvision\main.py
if errorlevel 1 pause
