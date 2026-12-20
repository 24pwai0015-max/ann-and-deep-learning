@echo off
setlocal
pushd "%~dp0" || exit /b 1
"..\..\venv\Scripts\python.exe" -E -s -B -m demo.missions %*
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
