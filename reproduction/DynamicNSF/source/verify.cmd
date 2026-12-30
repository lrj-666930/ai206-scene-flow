@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py >nul 2>nul
if errorlevel 1 (
  python reproduce.py verify
) else (
  py -3 reproduce.py verify
)
set "rc=%errorlevel%"
if not "%rc%"=="0" echo FAILED - Check Python 3.12 and fully extract the ZIP.
popd
pause
exit /b %rc%
