import MetaTrader5 as mt5
import time
import logging
import numpy as np
from pathlib import Path
from config import config

logger = logging.getLogger(__name__)

class MetaTraderClient:
    def __init__(self):
        self.connected = False
        self.mt5_path = Path(config.MT5_PATH)
        self._validate_mt5_path()
        
        self.trading_config = {
            'magic_number': 234000,
            'deviation': 20,
            'lot_size': config.LOT_SIZE
        }

    def _validate_mt5_path(self):
        if not self.mt5_path.exists():
            raise FileNotFoundError(f"MT5 terminal not found at {config.MT5_PATH}")
        
    def initialize(self):
        """Main initialization method"""
        if self.connected:
            return True, "Already connected"

        for attempt in range(1, config.MT5_RETRY_COUNT + 1):
            try:
                if not mt5.initialize(
                    path=str(self.mt5_path),
                    login=config.MT5_ACCOUNT,
                    password=config.MT5_PASSWORD,
                    server=config.MT5_SERVER,
                    timeout=60000
                ):
                    raise ConnectionError(f"MT5 initialization failed: {mt5.last_error()}")
                
                if not mt5.login(config.MT5_ACCOUNT, config.MT5_PASSWORD, config.MT5_SERVER):
                    raise ConnectionError(f"Login failed: {mt5.last_error()}")
                
                if not mt5.symbol_select(config.MT5_SYMBOL, True):
                    raise ConnectionError("Symbol selection failed")
                
                self.connected = True
                logger.info("MT5 connection established")
                return True, "Connected successfully"
                
            except Exception as e:
                logger.error(f"Connection attempt {attempt} failed: {str(e)}")
                self.shutdown()
                if attempt < config.MT5_RETRY_COUNT:
                    time.sleep(config.MT5_RETRY_DELAY)
        
        return False, "Failed to connect after retries"

    def _connect(self):
        """Internal connection logic"""
        if not mt5.initialize(
            path=str(self.mt5_path),
            login=config.MT5_ACCOUNT,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER,
            timeout=60000
        ):
            return False, f"MT5 initialization failed: {mt5.last_error()}"
        
        if not mt5.login(config.MT5_ACCOUNT, config.MT5_PASSWORD, config.MT5_SERVER):
            return False, f"Login failed: {mt5.last_error()}"
        
        if not mt5.symbol_select(config.MT5_SYMBOL, True):
            return False, "Symbol selection failed"
        
        self.connected = True
        return True, "Connected successfully"

    def disconnect(self):
        try:
            mt5.shutdown()
            self.connected = False
            logger.info("MT5 connection closed")
        except Exception as e:
            logger.error(f"Shutdown error: {str(e)}")

    @property
    def is_connected(self):
        try:
            return mt5.terminal_info() is not None
        except:
            return False

    def get_rates(self, count=300):
        try:
            rates = mt5.copy_rates_from_pos(
                config.MT5_SYMBOL,
                getattr(mt5, f'TIMEFRAME_{config.MT5_TIMEFRAME}'),
                0,
                count
            )
            return rates if isinstance(rates, np.ndarray) and rates.size > 0 else None
        except Exception as e:
            logger.error(f"Error getting rates: {str(e)}")
            return None

    def get_current_price(self):
        try:
            tick = mt5.symbol_info_tick(config.MT5_SYMBOL)
            return tick.ask if tick else 0.0
        except Exception as e:
            logger.error(f"Price check error: {str(e)}")
            return 0.0

    def execute_trade(self, signal):
        """Execute trade based on signal (BUY/SELL)"""
        try:
            symbol_info = mt5.symbol_info(config.MT5_SYMBOL)
            if not symbol_info or symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
                return False, "Symbol not tradable"

            tick = mt5.symbol_info_tick(config.MT5_SYMBOL)
            if not tick:
                return False, "Price unavailable"

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": config.MT5_SYMBOL,
                "volume": self.trading_config['lot_size'],
                "type": mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL,
                "price": tick.ask if signal == "BUY" else tick.bid,
                "deviation": self.trading_config['deviation'],
                "magic": self.trading_config['magic_number'],
                "comment": "Strategy Execution",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }

            result = mt5.order_send(request)
            time.sleep(0.5)  # Rate limit protection

            if result.retcode != mt5.TRADE_RETCODE_DONE:
                return False, f"Trade failed: {result.comment} (Code: {result.retcode})"
            
            return True, "Trade executed successfully"

        except Exception as e:
            return False, f"Execution error: {str(e)}"
        
    def shutdown(self):
        """Proper cleanup method"""
        try:
            if self.connected:
                mt5.shutdown()
                logger.info("MT5 connection closed properly")
        except Exception as e:
            logger.error(f"Shutdown error: {str(e)}")
        finally:
            self.connected = False


mt5_client = MetaTraderClient()