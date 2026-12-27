@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "INPUT=%~1"
if not defined INPUT set "INPUT=runs\v2\sources\flirt.webm"
"%PY%" -X utf8 -m pwsn.predict --video "%INPUT%" --limit 300
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
