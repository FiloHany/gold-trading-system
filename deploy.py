import os
import subprocess
import shutil
import sys
from icon import create_icon

def check_requirements():
    """Check if all required tools are installed"""
    try:
        import PyInstaller
        import PIL
        import PyQt6
        import MetaTrader5
        return True
    except ImportError as e:
        print(f"Missing requirement: {e}")
        return False

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller", "pillow"])

def create_distribution():
    """Create the distributable package"""
    # Create icon
    print("Creating application icon...")
    create_icon()
    
    # Build the application
    print("Building application...")
    subprocess.check_call([sys.executable, "build.py"])
    
    # Create ZIP archive
    print("Creating ZIP archive...")
    shutil.make_archive("GoldTradingSystem", "zip", "dist/GoldTradingSystem")

def main():
    print("=== Gold Trading System Deployment ===")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)
    
    # Check and install requirements
    if not check_requirements():
        print("Installing missing requirements...")
        install_requirements()
    
    # Create distribution
    create_distribution()
    
    print("\nDeployment completed successfully!")
    print("The following files have been created:")
    print("1. dist/GoldTradingSystem/ - Application folder")
    print("2. GoldTradingSystem.zip - Compressed distribution")

if __name__ == "__main__":
    main() 