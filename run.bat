@echo off
REM WiFiDensePose Windows Batch Script
REM Run from project root: d:\Project\WifiDensePose

setlocal enabledelayedexpansion

if "%1"=="" (
    echo.
    echo WiFiDensePose Commands
    echo ======================
    echo.
    echo Usage: run.bat [command]
    echo.
    echo Commands:
    echo   install        - Install Python dependencies
    echo   install-dev    - Install dev dependencies
    echo   test           - Run unit tests
    echo   lint           - Run linting
    echo   format         - Format code with black
    echo   collect-data   - Collect CSI training data
    echo   train          - Train pose model
    echo   api            - Start FastAPI server
    echo   frontend       - Start React frontend
    echo   clean          - Clean artifacts
    echo.
    goto :eof
)

if "%1"=="install" (
    echo [*] Installing dependencies...
    pip install -r requirements.txt
    cd frontend
    call npm install
    cd ..
    echo [OK] Installation complete
    goto :eof
)

if "%1"=="install-dev" (
    echo [*] Installing dev dependencies...
    pip install -r requirements.txt
    pip install pytest pytest-cov pytest-asyncio black flake8 mypy jupyter
    cd frontend
    call npm install
    cd ..
    echo [OK] Dev installation complete
    goto :eof
)

if "%1"=="test" (
    echo [*] Running tests...
    pytest tests/ -v --cov=ml --cov=app
    goto :eof
)

if "%1"=="lint" (
    echo [*] Running linter...
    flake8 ml\ app\ tools\ --max-line-length=100
    goto :eof
)

if "%1"=="format" (
    echo [*] Formatting code...
    black ml\ app\ tools\ tests\
    goto :eof
)

if "%1"=="collect-data" (
    echo [*] Starting CSI data collection...
    set port=%2
    if "!port!"=="" set port=COM3
    set label=%3
    if "!label!"=="" set label=walking
    set duration=%4
    if "!duration!"=="" set duration=60
    echo Collecting data to !port! for activity: !label! (duration: !duration!s)
    python tools\csi_data_collector.py --port !port! --label !label! --duration !duration!
    goto :eof
)

if "%1"=="train" (
    echo [*] Starting model training...
    python -m ml.scripts.train --config ml\configs\base.yaml --help
    goto :eof
)

if "%1"=="api" (
    echo [*] Starting FastAPI server...
    echo [INFO] API will be at http://localhost:8000
    echo [INFO] Docs at http://localhost:8000/docs
    uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
    goto :eof
)

if "%1"=="frontend" (
    echo [*] Starting React frontend...
    cd frontend
    call npm run dev
    cd ..
    goto :eof
)

if "%1"=="clean" (
    echo [*] Cleaning artifacts...
    for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
    for /d /r . %%d in (.pytest_cache) do @if exist "%%d" rd /s /q "%%d"
    for /d /r . %%d in (.mypy_cache) do @if exist "%%d" rd /s /q "%%d"
    rmdir /s /q build dist 2>nul
    cd frontend
    if exist "node_modules" rmdir /s /q node_modules
    if exist "dist" rmdir /s /q dist
    cd ..
    echo [OK] Cleanup complete
    goto :eof
)

echo Unknown command: %1
echo Run 'run.bat' with no arguments for help
