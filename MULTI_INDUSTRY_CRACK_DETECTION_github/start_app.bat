@echo off
title Multi-Industry Crack Detection - start page
cd /d "%~dp0"
echo ============================================================
echo   MULTI-INDUSTRY CRACK DETECTION - start page
echo   Your browser will open at http://127.0.0.1:7850
echo   Choose STEEL, CONCRETE or SOLAR there.
echo   Keep THIS window open while you use the apps.
echo ============================================================
rem The start page needs only plain Python: use the STEEL .venv, or the CONCRETE one if STEEL is missing.
set "PY="
if exist "STEEL\.venv\Scripts\python.exe" set "PY=STEEL\.venv\Scripts\python.exe"
if not defined PY if exist "CONCRETE\.venv\Scripts\python.exe" set "PY=CONCRETE\.venv\Scripts\python.exe"
if not defined PY (
  echo ERROR: no Python environment found in STEEL\.venv or CONCRETE\.venv
  echo On a new laptop: first double-click STEEL\setup_new_laptop.bat and CONCRETE\setup_new_laptop.bat
  pause
  exit /b 1
)
"%PY%" launcher.py
echo.
echo The start page has stopped.
pause
