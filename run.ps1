# ISS Orbit Intelligence - Localhost PowerShell Launcher
# Developers: Revaa M, Rishitha R, Harini S

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  ISS ORBIT INTELLIGENCE - LOCAL HOST SERVER LAUNCHER   " -ForegroundColor White
Write-Host "  Developers: Revaa M, Rishitha R, Harini S             " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $PSScriptRoot

# Suppress Streamlit onboarding prompts
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:STREAMLIT_SERVER_HEADLESS = "false"
$env:STREAMLIT_SERVER_PORT = "8501"
$env:STREAMLIT_SERVER_ADDRESS = "127.0.0.1"

# Ensure credentials.toml exists to prevent interactive prompt
$credDir = "$HOME\.streamlit"
$credFile = "$credDir\credentials.toml"
if (-not (Test-Path $credDir)) { New-Item -ItemType Directory -Path $credDir -Force | Out-Null }
if (-not (Test-Path $credFile)) {
    "[general]`nemail = `"`"" | Out-File -FilePath $credFile -Encoding ascii
}

# Locate Python binary
$pythonPath = "C:\Python314\python.exe"
if (-not (Test-Path $pythonPath)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $pythonPath = $cmd.Source
    } else {
        Write-Host "[ERROR] Python could not be located on this system." -ForegroundColor Red
        Read-Host "Press Enter to exit..."
        exit 1
    }
}

Write-Host "Using Python: $pythonPath" -ForegroundColor Green
Write-Host ""
Write-Host "Local URL: http://127.0.0.1:8501" -ForegroundColor Yellow
Write-Host "Local URL: http://localhost:8501" -ForegroundColor Yellow
Write-Host "To terminate the server, press Ctrl + C." -ForegroundColor DarkGray
Write-Host ""

# Start browser after brief delay
Start-Process -FilePath "powershell" -ArgumentList "-Command", "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:8501'" -WindowStyle Hidden

# Launch Streamlit
& $pythonPath -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
