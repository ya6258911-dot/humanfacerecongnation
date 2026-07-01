@echo off
title Installing Emotion AI Libraries...
color 0A
echo.
echo ================================================
echo   Emotion AI - Library Installation
echo   Please wait, downloading packages...
echo   (Internet speed ke hisab se time lagega)
echo ================================================
echo.

echo [1/6] Installing opencv-python...
pip install opencv-python --user
echo.

echo [2/6] Installing numpy...
pip install numpy --user
echo.

echo [3/6] Installing flask...
pip install flask --user
echo.

echo [4/6] Installing flask-socketio...
pip install flask-socketio --user
echo.

echo [5/6] Installing eventlet...
pip install eventlet --user
echo.

echo [6/6] Installing deepface (LARGEST - 200MB+, slow internet pe 10-20 min lagenge)...
pip install deepface --user
echo.

echo ================================================
echo   Checking what installed...
echo ================================================
pip show opencv-python deepface flask flask-socketio eventlet numpy 2>&1

echo.
echo ================================================
echo   Done! Ab run karo:
echo   python app.py
echo ================================================
pause
