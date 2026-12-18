@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Installing... (one time only)
py -3 -m venv .venv 2>nul || python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m playwright install chromium
echo.
echo Setup finished. Now double-click start_windows.bat
pause
