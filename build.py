import PyInstaller.__main__
import os
import shutil

def build_app():
    # Clean previous builds
    if os.path.exists("dist"):
        shutil.rmtree("dist")
    if os.path.exists("build"):
        shutil.rmtree("build")
        
    # Create the executable
    PyInstaller.__main__.run([
        'trading_app.py',
        '--name=GoldTradingSystem',
        '--onedir',
        '--windowed',
        '--icon=icon.ico',
        '--add-data=Auto_trade.py;.',
        '--add-data=Auto_trade_v2.py;.',
        '--add-data=Auto_trade_v3.py;.',
        '--hidden-import=sklearn.metrics',
        '--hidden-import=xgboost',
        '--hidden-import=MetaTrader5',
        '--hidden-import=pandas',
        '--hidden-import=numpy',
        '--noconsole',
        '--clean'
    ])
    
    # Copy additional files
    shutil.copy('requirements.txt', 'dist/GoldTradingSystem/')
    
    # Create README
    with open('dist/GoldTradingSystem/README.txt', 'w') as f:
        f.write("""Gold Trading System
=================

This is an automated trading system for gold (XAUUSD) using multiple trading strategies.

Setup Instructions:
1. Install MetaTrader 5
2. Create a demo or live account
3. Run GoldTradingSystem.exe
4. Enter your MT5 credentials in the settings
5. Select your preferred trading model version
6. Click Start Trading to begin

For support, please contact support@goldtrading.com

Note: Trading involves risk. Please use this system responsibly.""")

if __name__ == "__main__":
    build_app() 