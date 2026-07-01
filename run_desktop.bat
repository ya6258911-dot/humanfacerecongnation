@echo off
title Emotion AI - Desktop
color 0B
call venv\Scripts\activate.bat
echo.
echo  Starting Emotion AI Desktop Window...
echo  Press Q inside the window to quit.
echo.
python emotion_detector.py
pause
