import logging
from pathlib import Path
from datetime import datetime
import sys

def configure_logging(level=logging.INFO):
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f"{datetime.now().strftime('%Y-%m-%d')}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Configure third-party loggers
    logging.getLogger("telethon").setLevel(logging.WARNING)
    logging.getLogger("MetaTrader5").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)