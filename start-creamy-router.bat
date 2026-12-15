@echo off
setlocal EnableExtensions
title CreamyRouter - Unified AI Router ^& Agent Server

cd /d "%~dp0"

REM Ensure Cargo and Ollama are available on PATH
if exist "%USERPROFILE%\.cargo\bin" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
if exist "%LOCALAPPDATA%\Programs\Ollama" set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"

echo ============================================================
echo   CreamyRouter - Unified AI Router ^& Agent AI
echo   Web UI : http://127.0.0.1:8080
echo   API    : http://127.0.0.1:8080/v1
echo   Stop   : Press Ctrl+C in this window
echo ============================================================
echo.

REM Start Ollama in the background if installed and not already listening on 11434
where ollama >nul 2>&1
if %ERRORLEVEL%==0 (
    powershell -NoProfile -Command "try { $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 1; exit 0 } catch { exit 1 }" >nul 2>&1
    if errorlevel 1 (
        echo [CreamyRouter] Starting local Ollama service...
        start "Ollama Service" /min cmd /c "ollama serve"
        ping -n 3 127.0.0.1 >nul
    ) else (
        echo [CreamyRouter] Local Ollama service detected on 127.0.0.1:11434.
    )
) else (
    echo [CreamyRouter] Ollama not found on PATH; heuristic router fallback active.
)

echo.
if exist "target\release\creamy-router.exe" (
    echo [CreamyRouter] Starting release server...
    "target\release\creamy-router.exe"
) else if exist "target\debug\creamy-router.exe" (
    echo [CreamyRouter] Starting server...
    "target\debug\creamy-router.exe"
) else (
    echo [CreamyRouter] Building and starting via Cargo...
    cargo run --release
)

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo [CreamyRouter] Server stopped (exit code %EXIT_CODE%).
echo Press any key to close this window...
pause >nul
exit /b %EXIT_CODE%
