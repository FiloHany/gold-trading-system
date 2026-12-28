import os
from pathlib import Path

class Config:
    # MT5 Configuration
    MT5_ACCOUNT = int(os.getenv('MT5_ACCOUNT', 0))
    MT5_PASSWORD = os.getenv('MT5_PASSWORD', 'REDACTED')
    MT5_SERVER = os.getenv('MT5_SERVER', 'MetaQuotes-Demo')
    MT5_SYMBOL = 'XAUUSD'
    MT5_TIMEFRAME = 'M15'
    MT5_PATH = os.getenv('MT5_PATH', 'C:/Program Files/MetaTrader 5/terminal64.exe')
    
    # Telegram Configuration
    TELEGRAM_API_ID = int(os.getenv('TELEGRAM_API_ID', 0))
    TELEGRAM_API_HASH = os.getenv('TELEGRAM_API_HASH', 'REDACTED')
    TELEGRAM_PHONE = os.getenv('TELEGRAM_PHONE', 'REDACTED')
    NEWS_SOURCE_CHANNEL = int(os.getenv('NEWS_SOURCE_CHANNEL', -1001553353663))
    REPORT_CHANNEL = int(os.getenv('REPORT_CHANNEL', -4505165286))
    
    # Strategy Parameters
    EMA_PERIODS = [5, 8, 13]
    RSI_PERIOD = 14
    NEWS_KEYWORDS = ["أخبار", "تراجع", "مؤشرات", "الدولار", "للدولار", "اقتصاد", "السعر", "ذهب", "XAUUSD"]

    
    # Risk Management
    LOT_SIZE = 0.25
    STOP_LOSS_PIPS = 50
    TAKE_PROFIT_PIPS = 100
    
    # System Parameters
    CONFIRMATION_TIMEOUT = 900  # 15 minutes
    HEALTH_CHECK_INTERVAL = 1800  # 30 minutes
    OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY', 'REDACTED')
    MT5_RETRY_COUNT = 3
    MT5_RETRY_DELAY = 5

config = Config()