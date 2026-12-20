@echo off
setlocal
pushd "%~dp0" || exit /b 1
"..\..\venv\Scripts\python.exe" -E -s -B -u -m models.cnn_webcam %*
set "result=%errorlevel%"
popd
if "%~1"=="" pause
exit /b %result%
