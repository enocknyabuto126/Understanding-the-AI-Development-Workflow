#!/bin/bash

echo "========================================"
echo "Hospital Readmission Prediction System"
echo "Installation Script for Linux/Mac"
echo "========================================"
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8 or higher"
    echo "On Ubuntu/Debian: sudo apt-get install python3 python3-pip"
    echo "On CentOS/RHEL: sudo yum install python3 python3-pip"
    echo "On macOS: brew install python3"
    exit 1
fi

# Check Python version
python_version=$(python3 -c "import sys; print('.'.join(map(str, sys.version_info[:2])))")
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "ERROR: Python version $python_version is too old. Required: $required_version or higher"
    exit 1
fi

echo "Python $python_version found. Checking pip..."

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "ERROR: pip3 is not installed"
    echo "Please install pip3 for Python 3"
    exit 1
fi

echo "Installing required packages..."
pip3 install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install required packages"
    echo "Please check your internet connection and try again"
    exit 1
fi

echo
echo "========================================"
echo "Installation completed successfully!"
echo "========================================"
echo
echo "To test the system, run:"
echo "  python3 test_system.py"
echo
echo "To run the full system, run:"
echo "  python3 hospital_readmission_prediction.py"
echo
echo "For quick demo, run:"
echo "  python3 test_system.py --quick"
echo

# Make the script executable
chmod +x test_system.py
chmod +x hospital_readmission_prediction.py

echo "Scripts made executable."
echo
