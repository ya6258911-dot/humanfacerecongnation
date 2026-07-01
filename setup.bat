@echo off
title Emotion AI - Setup
color 0B
echo.
echo  =====================================================
echo    EMOTION AI - Human Emotion Detection System
echo    Setup Script
echo  =====================================================
echo.

echo  [1/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo  [ERROR] Python not found. Install Python 3.9+ first.
    pause & exit /b 1
)

echo  [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo  [3/4] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo  [4/4] Installing packages (this may take 2-5 minutes)...
pip install -r requirements.txt

echo.
echo  =====================================================
echo   Setup Complete!
echo  =====================================================
echo.
echo   Run options:
echo   1. Web App (Browser):   run_web.bat
echo   2. Desktop Window:      run_desktop.bat
echo.
pause
