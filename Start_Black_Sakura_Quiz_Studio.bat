@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "dist\Visual Quiz Assistant\Visual Quiz Assistant.exe" (
    start "" "dist\Visual Quiz Assistant\Visual Quiz Assistant.exe"
) else (
    python main.py
)
