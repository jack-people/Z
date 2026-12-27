@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "CLIP=%~1"
if not defined CLIP set "CLIP=runs\v2\sources\flirt.webm"
"%PY%" -X utf8 -m v2.predict --video "%CLIP%" --out "runs\v2\latest"
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
