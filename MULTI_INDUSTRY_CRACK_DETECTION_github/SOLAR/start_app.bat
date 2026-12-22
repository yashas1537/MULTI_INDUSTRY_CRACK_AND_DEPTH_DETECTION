@echo off
title Solar Panel Defect AI
cd /d "%~dp0"
echo ============================================================
echo   SOLAR PANEL DEFECT AI - starting the web app ...
echo   Your browser will open at http://127.0.0.1:7880
echo   Keep THIS window open while you use the app.
echo   To stop the app: close this window (or press Ctrl+C).
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: the Python environment .venv was not found in %CD%
  echo On a new laptop: first double-click setup_new_laptop.bat
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import gradio, torch" >nul 2>&1
if errorlevel 1 (
  echo ERROR: the Python environment .venv does not work on this laptop
  echo ^(it was probably copied from another laptop^). Double-click setup_new_laptop.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app\app.py
echo.
echo The app has stopped.
pause
