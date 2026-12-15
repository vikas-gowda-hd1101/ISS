@echo off
title ISS Orbit Intelligence - Flight Dynamics Console
echo ========================================================
echo   ISS ORBIT INTELLIGENCE - LOCAL HOST SERVER LAUNCHER
echo   Developers: Revaa M, Rishitha R, Harini S
echo ========================================================
echo.

cd /d "%~dp0"

:: Suppress Streamlit onboarding prompts and email capture
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set STREAMLIT_SERVER_HEADLESS=false
set STREAMLIT_SERVER_PORT=8501
set STREAMLIT_SERVER_ADDRESS=127.0.0.1

:: Ensure user credentials.toml exists to prevent interactive prompt
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general] > "%USERPROFILE%\.streamlit\credentials.toml"
    echo email = "" >> "%USERPROFILE%\.streamlit\credentials.toml"
)

:: Free port 8501 if previously occupied by a stale server
echo [1/3] Checking port 8501 availability...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.OwningProcess -gt 0 } | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>&1

:: Locate Python binary
echo [2/3] Locating Python environment...
if exist "C:\Python314\python.exe" (
    set "PY_CMD=C:\Python314\python.exe"
) else (
    set "PY_CMD=python"
)

echo Using Python: %PY_CMD%
echo.

echo [3/3] Starting Local Mission Operations Server...
echo ========================================================
echo   Local Web Interface: http://127.0.0.1:8501
echo   Local Web Interface: http://localhost:8501
echo ========================================================
echo.
echo To terminate the server, press Ctrl + C in this terminal window.
echo.

:: Automatically open browser after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8501"

:: Start Streamlit server bound to 127.0.0.1 (IPv4 loopback)
"%PY_CMD%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Streamlit exited with an error code %errorlevel%.
    pause
)
