import os
import zipfile
from datetime import datetime

def create_deployment_zip():
    # Get absolute paths for all files
    base_dir = r"F:\Telegram Trading\gold_Trad\GoldTradingSystem"
    
    # Files to include in the zip with their paths
    files_to_zip = {
        'trading_app.py': os.path.join(base_dir, 'trading_app.py'),
        'requirements.txt': os.path.join(base_dir, 'requirements.txt'),
        'Dockerfile': os.path.join(base_dir, 'Dockerfile'),
        'docker-compose.yml': os.path.join(base_dir, 'docker-compose.yml'),
        'env.template': os.path.join(base_dir, 'env.template'),
        'README.md': os.path.join(base_dir, 'README.md'),
        'icon.ico': os.path.join(base_dir, 'icon.ico'),
        'Auto_trade.py': os.path.join(base_dir, 'Auto_trade.py'),
        'Auto_trade_v2.py': os.path.join(base_dir, 'Auto_trade_v2.py'),
        'Auto_trade_v3.py': os.path.join(base_dir, 'Auto_trade_v3.py')
    }
    
    # Create zip filename with timestamp
    zip_filename = f'gold_trading_system_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
    zip_path = os.path.join(base_dir, zip_filename)
    
    # Create the zip file
    print(f"Creating deployment package: {zip_filename}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename, filepath in files_to_zip.items():
            if os.path.exists(filepath):
                print(f"Adding {filename} to zip...")
                zipf.write(filepath, filename)  # Store with simple filename
            else:
                print(f"Warning: {filename} not found at {filepath}, skipping...")
    
    print(f"\nDeployment package created successfully: {zip_filename}")
    print(f"Location: {zip_path}")
    print("You can now send this zip file to another computer.")

if __name__ == "__main__":
    create_deployment_zip() 