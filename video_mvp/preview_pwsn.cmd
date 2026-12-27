@echo off
setlocal DisableDelayedExpansion
set "INPUT=%~f1"
pushd "%~dp0" || exit /b 1
if not defined INPUT set "INPUT=runs\v2\sources\flirt.webm"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo Running local PWSN-4 and V2 tests. Please wait...
set "OPTION="
if /i "%~2"=="--no-open" set "OPTION=--no-open"
"%PY%" -X utf8 -u -m pwsn.preview --video "%INPUT%" %OPTION%
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" if not defined OPTION pause
exit /b %RESULT%
