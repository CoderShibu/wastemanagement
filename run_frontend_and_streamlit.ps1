<#
PowerShell helper to start the frontend (vite preview) and Streamlit app concurrently.

Usage: Open PowerShell in project root and run:
    .\run_frontend_and_streamlit.ps1

This script will start the frontend preview (serves `frontend/dist`) and then start Streamlit
for `real_waste_detector.py`. Both processes are started as background jobs so you can view
their output in separate terminals or stop them with Stop-Job.
#>

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$frontendDir = Join-Path $projectRoot 'frontend'

Write-Host "Starting frontend preview in: $frontendDir"
Push-Location $frontendDir

# Start the preview server (vite) in a separate PowerShell process
Start-Process -NoNewWindow -FilePath 'powershell' -ArgumentList "-NoExit","-Command","npm run preview"
Pop-Location

Start-Sleep -Seconds 1

Write-Host "Starting Streamlit app (real_waste_detector.py) using .venv Python"
$venvPython = Join-Path $projectRoot '.venv\Scripts\python'
if (-Not (Test-Path $venvPython)) {
    Write-Host "Warning: .venv python not found at $venvPython. Falling back to system python." -ForegroundColor Yellow
    $venvPython = 'python'
}

Start-Process -NoNewWindow -FilePath $venvPython -ArgumentList "-m","streamlit","run","real_waste_detector.py"

Write-Host "Frontend preview and Streamlit app started."
Write-Host "Open the frontend at http://localhost:4173 (vite preview) or the Streamlit UI at http://localhost:8501"
