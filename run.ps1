# WiFiDensePose PowerShell Script
# Run from project root: d:\Project\WifiDensePose

param(
    [Parameter(Position=0)]
    [string]$Command = "help",
    
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$Args
)

function Show-Help {
    Write-Host "`n" -ForegroundColor Cyan
    Write-Host "WiFiDensePose Commands" -ForegroundColor Cyan
    Write-Host "=====================`n" -ForegroundColor Cyan
    
    @"
Usage: .\run.ps1 [command] [args]

Commands:

  install              Install Python dependencies
  install-dev          Install dev dependencies
  test                 Run unit tests
  lint                 Run linting
  format               Format code with black
  collect-data PORT LABEL DURATION
                       Collect CSI training data
                       Example: .\run.ps1 collect-data COM3 walking 60
  train                Train pose model
  api                  Start FastAPI server
  frontend             Start React frontend
  clean                Clean artifacts

Examples:
  .\run.ps1 install
  .\run.ps1 collect-data COM3 walking 60
  .\run.ps1 test
  .\run.ps1 api

"@
}

function Invoke-Install {
    Write-Host "[*] Installing dependencies..." -ForegroundColor Yellow
    
    pip install -r requirements.txt
    
    Push-Location frontend
    npm install
    Pop-Location
    
    Write-Host "[OK] Installation complete" -ForegroundColor Green
}

function Invoke-InstallDev {
    Write-Host "[*] Installing dev dependencies..." -ForegroundColor Yellow
    
    pip install -r requirements.txt
    pip install pytest pytest-cov pytest-asyncio black flake8 mypy jupyter
    
    Push-Location frontend
    npm install
    Pop-Location
    
    Write-Host "[OK] Dev installation complete" -ForegroundColor Green
}

function Invoke-Test {
    Write-Host "[*] Running tests..." -ForegroundColor Yellow
    pytest tests/ -v --cov=ml --cov=app
}

function Invoke-Lint {
    Write-Host "[*] Running linter..." -ForegroundColor Yellow
    flake8 ml app tools --max-line-length=100
}

function Invoke-Format {
    Write-Host "[*] Formatting code..." -ForegroundColor Yellow
    black ml app tools tests
    Write-Host "[OK] Formatting complete" -ForegroundColor Green
}

function Invoke-CollectData {
    $port = if ($Args.Count -gt 0) { $Args[0] } else { "COM3" }
    $label = if ($Args.Count -gt 1) { $Args[1] } else { "walking" }
    $duration = if ($Args.Count -gt 2) { $Args[2] } else { 60 }
    
    Write-Host "[*] Starting CSI data collection..." -ForegroundColor Yellow
    Write-Host "Port: $port | Label: $label | Duration: $duration seconds" -ForegroundColor Cyan
    
    python tools/csi_data_collector.py --port $port --label $label --duration $duration
}

function Invoke-Train {
    Write-Host "[*] Starting model training..." -ForegroundColor Yellow
    python -m ml.scripts.train --config ml/configs/base.yaml --help
}

function Invoke-API {
    Write-Host "[*] Starting FastAPI server..." -ForegroundColor Yellow
    Write-Host "[INFO] API will be at http://localhost:8000" -ForegroundColor Cyan
    Write-Host "[INFO] Docs at http://localhost:8000/docs" -ForegroundColor Cyan
    Write-Host "[INFO] Press Ctrl+C to stop`n" -ForegroundColor Cyan
    
    uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
}

function Invoke-Frontend {
    Write-Host "[*] Starting React frontend..." -ForegroundColor Yellow
    Write-Host "[INFO] Frontend at http://localhost:3000`n" -ForegroundColor Cyan
    
    Push-Location frontend
    npm run dev
    Pop-Location
}

function Invoke-Clean {
    Write-Host "[*] Cleaning artifacts..." -ForegroundColor Yellow
    
    Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
    Get-ChildItem -Recurse -Directory -Filter .pytest_cache | Remove-Item -Recurse -Force
    Get-ChildItem -Recurse -Directory -Filter .mypy_cache | Remove-Item -Recurse -Force
    
    if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
    if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }
    
    Push-Location frontend -ErrorAction SilentlyContinue
    if (Test-Path "node_modules") { Remove-Item -Recurse -Force "node_modules" }
    if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }
    Pop-Location -ErrorAction SilentlyContinue
    
    Write-Host "[OK] Cleanup complete" -ForegroundColor Green
}

# Main execution
switch ($Command.ToLower()) {
    "help" { Show-Help }
    "install" { Invoke-Install }
    "install-dev" { Invoke-InstallDev }
    "test" { Invoke-Test }
    "lint" { Invoke-Lint }
    "format" { Invoke-Format }
    "collect-data" { Invoke-CollectData @Args }
    "train" { Invoke-Train }
    "api" { Invoke-API }
    "frontend" { Invoke-Frontend }
    "clean" { Invoke-Clean }
    default {
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Show-Help
    }
}
