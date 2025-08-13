@echo off
echo ========================================
echo Hospital Readmission Prediction System
echo Installation Script for Windows
echo ========================================
echo.

echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://python.org
    pause
    exit /b 1
)

echo Python found. Checking version...
python -c "import sys; print('Python version:', sys.version)" 2>nul
if errorlevel 1 (
    echo ERROR: Python version check failed
    pause
    exit /b 1
)

echo.
echo Installing required packages...
pip install -r requirements.txt

if errorlevel 1 (
    echo ERROR: Failed to install required packages
    echo Please check your internet connection and try again
    pause
    exit /b 1
)

echo.
echo ========================================
echo Installation completed successfully!
echo ========================================
echo.
echo To test the system, run:
echo   python test_system.py
echo.
echo To run the full system, run:
echo   python hospital_readmission_prediction.py
echo.
echo For quick demo, run:
echo   python test_system.py --quick
echo.
pause
