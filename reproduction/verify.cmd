@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
    python one_click.py
) else (
    py -3.12 one_click.py
)
pause
