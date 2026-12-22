@echo off
title Concrete Crack AI - setup
cd /d "%~dp0"
echo ============================================================
echo   CONCRETE CRACK AI - one-time setup for THIS laptop
echo   Needs internet. Takes about 5-20 minutes.
echo   Keep this window open until it says SETUP FINISHED.
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_new_laptop.ps1"
echo.
pause
