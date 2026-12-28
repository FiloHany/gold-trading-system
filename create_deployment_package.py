import os
import shutil
import zipfile

def create_deployment_package():
    """Create a deployment package with all necessary files."""
    # Files to include
    files = [
        'Dockerfile',
        'docker-compose.yml',
        '.env.template',
        'README.md',
        'requirements.txt',
        'trading_app.py',
        'Auto_trade.py',
        'Auto_trade_v2.py',
        'Auto_trade_v3.py',
        'icon.ico'
    ]
    
    # Create deployment directory
    deploy_dir = 'deployment_package'
    if os.path.exists(deploy_dir):
        shutil.rmtree(deploy_dir)
    os.makedirs(deploy_dir)
    
    # Copy files
    for file in files:
        if os.path.exists(file):
            shutil.copy2(file, os.path.join(deploy_dir, file))
    
    # Create logs directory
    os.makedirs(os.path.join(deploy_dir, 'logs'), exist_ok=True)
    
    # Create ZIP file
    with zipfile.ZipFile('GoldTradingSystem_Deploy.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(deploy_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, deploy_dir)
                zipf.write(file_path, arcname)
    
    # Cleanup
    shutil.rmtree(deploy_dir)
    
    print("Deployment package created: GoldTradingSystem_Deploy.zip")
    print("\nInstructions:")
    print("1. Send this ZIP file to the target computer")
    print("2. Follow the instructions in README.md to deploy")

if __name__ == "__main__":
    create_deployment_package() 