@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -X utf8 quick.py
) else (
  py -3 -X utf8 quick.py
)
if errorlevel 1 echo Check your Python 3 installation and extract the complete ZIP first.
pause
