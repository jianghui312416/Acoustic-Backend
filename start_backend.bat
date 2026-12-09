@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================
echo  Acoustic Backend
echo  API : http://127.0.0.1:8888/
echo  Docs: http://127.0.0.1:8888/docs
echo ============================================
echo.

"%PY%" -m backworker.backend_worker

echo.
echo Backend stopped. Exit code: %errorlevel%
pause
