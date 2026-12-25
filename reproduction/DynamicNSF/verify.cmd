@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py >nul 2>nul
if errorlevel 1 (
  python one_click.py
) else (
  py -3 one_click.py
)
set "rc=%errorlevel%"
if not "%rc%"=="0" echo FAILED - Check Python 3.12 and fully extract the ZIP.
popd
pause
exit /b %rc%
