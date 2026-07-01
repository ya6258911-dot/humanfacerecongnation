@echo off
title Emotion AI - Web App
color 0B
call venv\Scripts\activate.bat
echo.
echo  Starting Emotion AI Web App...
echo  Open browser at:  http://localhost:5000
echo.
python app.py
pause
