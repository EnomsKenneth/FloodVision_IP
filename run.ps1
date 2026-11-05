$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
Write-Host "Starting FloodVision..." -ForegroundColor Cyan
& "$PSScriptRoot\venv\Scripts\streamlit.exe" run "$PSScriptRoot\app.py"
