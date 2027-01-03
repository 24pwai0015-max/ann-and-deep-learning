@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "..\..\venv\Scripts\python.exe" set "PY=..\..\venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo Loading MobileNetV2. Keep this window open while using the villa.
echo If the server is already running, visit http://127.0.0.1:8767/index.html?cnn=live^&film=1#delivery
"%PY%" -B casa_autonoma\mobile_server.py --open
if errorlevel 1 pause
