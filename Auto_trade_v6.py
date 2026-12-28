# For Auto trade gold on MT5 using EMA crossover Strategy with advanced trade management

# imports 
import MetaTrader5 as mt5
import pandas as pd
import time
import logging
import uuid
from datetime import datetime
from logging.handlers import RotatingFileHandler
import threading
import queue

# Setup logging with rotation
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(uuid)s] - %(message)s')
log_file = f'ema_trading_{datetime.now().strftime("%Y%m%d")}.log'
my_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
my_handler.setFormatter(log_formatter)
log = logging.getLogger('ema_trading')
log.setLevel(logging.INFO)
log.addHandler(my_handler)

# Add UUID filter to add the UUID to each log record
class UUIDFilter(logging.Filter):
    def __init__(self, name=''):
        super().__init__(name)
        self.uuid = "00000000"
        
    def filter(self, record):
        record.uuid = self.uuid
        return True
        
uuid_filter = UUIDFilter()
log.addFilter(uuid_filter)
def get_log_uuid():
    """Generate a short UUID for log correlation"""
    return str(uuid.uuid4())[:8]

def log_with_uuid(level, message):
    """Log with a UUID for correlation"""
    _uuid = get_log_uuid()
    logging.LogRecord.uuid = _uuid  # This line is problematic
    uuid_filter.uuid = _uuid
    if level == "INFO":
        log.info(message)
    elif level == "WARNING":
        log.warning(message)
    elif level == "ERROR":
        log.error(message)
    elif level == "CRITICAL":
        log.critical(message)
    return _uuid

# MT5 Connection Parameters
MT5_LOGIN = 0  # Your account login number
MT5_PASSWORD = "REDACTED"  # Your account password
MT5_SERVER = "MetaQuotes-Demo"  # Your broker server name

# Trading Parameters
symbol = "XAUUSD"             # For Gold, you might use "XAUUSD" or your broker's symbol naming
timeframe = mt5.TIMEFRAME_M15 # 15-minute timeframe
lot_size1 = 0.25              # Adjust the lot size as needed for the request with tp and sl
lot_size2 = 0.01              # Adjust the lot size as needed for the request without tp and sl
max_retries = 3               # Number of reconnection attempts
retry_delay = 10              # Seconds to wait between reconnection attempts

# ========== Fixed Stop Loss / Take Profit Settings (in pips) ==========
stop_loss_pips = 20          # 20 pips stop loss
take_profit_pips = 30        # 30 pips take profit

# ========== Number of TP/SL trades to open simultaneously ==========
tp_sl_trade_count = 4         # Number of trades to open with TP/SL

# ========== Thresholds for Occasional Market ==========
ema_threshold_pips = 15       # 15 pips difference threshold for determining occasional market
small_ema_threshold_pips = 5  # 5 pips threshold for small EMAs closeness

# Global variables to track market state
current_market_state = None
active_orders = {"buy": [], "sell": []}
previous_ema_relation = None

# Connection state cache
last_connection_check = 0
connection_check_interval = 60

# Queue for order operations to prevent race conditions
order_queue = queue.Queue()

# Cache for symbol info to avoid repeated API calls
symbol_info_cache = None
symbol_info_cache_time = 0
symbol_info_cache_duration = 300  # 5 minutes

class OrderOperation:
    """Class to encapsulate order operations for queue processing"""
    def __init__(self, operation_type, **kwargs):
        self.operation_type = operation_type
        self.args = kwargs
        self.result = None
        self.completed = False
        self.id = str(uuid.uuid4())[:8]

def get_log_uuid():
    """Generate a short UUID for log correlation"""
    return str(uuid.uuid4())[:8]

def log_with_uuid(level, message):
    """Log with a UUID for correlation"""
    _uuid = get_log_uuid()
    logging.LogRecord.uuid = _uuid
    if level == "INFO":
        log.info(message)
    elif level == "WARNING":
        log.warning(message)
    elif level == "ERROR":
        log.error(message)
    elif level == "CRITICAL":
        log.critical(message)
    return _uuid

def initialize_mt5():
    """Initialize connection to MetaTrader 5 with retry logic"""
    for attempt in range(max_retries):
        _uuid = log_with_uuid("INFO", f"Attempting to connect to MT5 (attempt {attempt+1}/{max_retries})")
        # Ensure MT5 is not already initialized
        mt5.shutdown()
        time.sleep(1)
        
        if mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER):
            info = mt5.terminal_info()
            if info is None:
                log_with_uuid("ERROR", "Failed to get terminal info after initialization")
                continue
                
            # Verify connection with a simple API call
            test_data = mt5.symbol_info(symbol)
            if test_data is None:
                log_with_uuid("ERROR", f"MT5 initialized but API test failed: {mt5.last_error()}")
                mt5.shutdown()
                time.sleep(2)
                continue
                
            log_with_uuid("INFO", f"MT5 connected successfully. Community: {info.community_account}, Connection: {info.connected}")
            return True
            
        log_with_uuid("ERROR", f"MT5 initialization failed: {mt5.last_error()}")
        if attempt < max_retries - 1:
            log_with_uuid("INFO", f"Retrying in {retry_delay} seconds…")
            time.sleep(retry_delay)
            
    log_with_uuid("CRITICAL", "Failed to connect to MT5 after multiple attempts. Exiting.")
    return False

def get_cached_symbol_info():
    """Get symbol info with caching to reduce API calls"""
    global symbol_info_cache, symbol_info_cache_time
    
    current_time = time.time()
    if (symbol_info_cache is None or 
        current_time - symbol_info_cache_time > symbol_info_cache_duration):
        
        for attempt in range(3):
            info = mt5.symbol_info(symbol)
            if info is not None:
                symbol_info_cache = info
                symbol_info_cache_time = current_time
                return info
            log_with_uuid("WARNING", f"Failed to get symbol info, attempt {attempt+1}/3")
            time.sleep(1)
            
        log_with_uuid("ERROR", f"All attempts to get symbol info failed")
        return None
        
    return symbol_info_cache

def check_connection_health():
    """Check if MT5 connection is still alive with caching for performance"""
    global last_connection_check
    
    current_time = time.time()
    if current_time - last_connection_check < connection_check_interval:
        return True
        
    last_connection_check = current_time
    
    # Perform a simple API call to check connection
    info = mt5.terminal_info()
    if info is None or not info.connected:
        log_with_uuid("WARNING", "MT5 connection lost. Attempting to reconnect...")
        return initialize_mt5()
        
    # Further test with an actual API call
    test = mt5.symbol_info_tick(symbol)
    if test is None:
        log_with_uuid("WARNING", "MT5 API not responding. Attempting to reconnect...")
        return initialize_mt5()
        
    return True

def compute_ema(dataframe, period):
    """Compute the Exponential Moving Average for a given period using the 'close' column."""
    return dataframe['close'].ewm(span=period, adjust=False).mean()

def get_positions(position_type=None):
    """Get open positions with optional filtering by type"""
    for attempt in range(3):
        positions = mt5.positions_get(symbol=symbol)
        if positions is not None:
            if position_type is not None:
                positions = [pos for pos in positions if pos.type == position_type]
            return positions
            
        error_code = mt5.last_error()
        if error_code == 0:  # No positions
            return []
            
        log_with_uuid("WARNING", f"Failed to get positions, error code: {error_code}, attempt {attempt+1}/3")
        if attempt < 2:
            time.sleep(1)
            
    log_with_uuid("ERROR", "All attempts to get positions failed")
    return []

def get_tp_sl_position_count(position_type):
    """Count the number of open positions with TP and SL for a given type"""
    positions = get_positions(position_type)
    return sum(1 for pos in positions if pos.tp != 0 and pos.sl != 0)

def has_tp_sl_positions(position_type):
    """Check if there are already open positions with TP and SL of the specified type"""
    positions = get_positions(position_type)
    return any(pos.tp != 0 and pos.sl != 0 for pos in positions)

def close_position(position):
    """Close a specific position with improved error handling"""
    _uuid = log_with_uuid("INFO", f"Attempting to close position #{position.ticket}, type: {position.type}")
    
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        log_with_uuid("ERROR", "No tick data; cannot close position")
        return False
        
    if position.type == mt5.ORDER_TYPE_BUY:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
    else:
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "position": position.ticket,
        "volume": position.volume,
        "type": order_type,
        "price": price,
        "deviation": 10,
        "magic": 234000,
        "comment": f"Close by EMA signal change - {_uuid}",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    for attempt in range(3):
        if not check_connection_health():
            log_with_uuid("ERROR", "Connection lost during close position attempt")
            time.sleep(2)
            continue
            
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            log_with_uuid("INFO", f"Successfully closed position #{position.ticket}")
            return True
            
        if result and result.retcode == mt5.TRADE_RETCODE_INVALID_ORDER:
            log_with_uuid("WARNING", f"Position #{position.ticket} already closed or doesn't exist")
            return True
            
        error_code = result.retcode if result else -1
        log_with_uuid("WARNING", f"Failed to close position #{position.ticket}, error code: {error_code}, attempt {attempt+1}/3")
        
        # Handle certain error codes differently
        if result and result.retcode == mt5.TRADE_RETCODE_INVALID_PRICE:
            # Get fresh price
            fresh_tick = mt5.symbol_info_tick(symbol)
            if fresh_tick:
                price = fresh_tick.bid if position.type == mt5.ORDER_TYPE_BUY else fresh_tick.ask
                request["price"] = price
                
        if attempt < 2:
            time.sleep(1)
            
    log_with_uuid("ERROR", f"All attempts to close position #{position.ticket} failed")
    return False

def close_positions_by_type(position_type):
    """Close all positions of a specific type with efficient batch processing"""
    positions = get_positions(position_type)
    if not positions:
        log_with_uuid("INFO", f"No {'BUY' if position_type == mt5.ORDER_TYPE_BUY else 'SELL'} positions to close")
        return True
        
    position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
    _uuid = log_with_uuid("INFO", f"Closing {len(positions)} {position_type_name} positions")
    
    # Sort by volume, close largest first (often most important)
    positions = sorted(positions, key=lambda p: p.volume, reverse=True)
    
    success = True
    for position in positions:
        if not close_position(position):
            success = False
        # Small delay between closures to avoid overwhelming MT5
        time.sleep(0.2)
        
    return success

def close_all_buy_positions():
    """Close all open BUY positions"""
    success = close_positions_by_type(mt5.ORDER_TYPE_BUY)
    if success:
        active_orders["buy"] = []
    return success

def close_all_sell_positions():
    """Close all open SELL positions"""
    success = close_positions_by_type(mt5.ORDER_TYPE_SELL)
    if success:
        active_orders["sell"] = []
    return success

def get_fixed_tp_sl(order_type):
    """Calculate fixed TP/SL based on predefined pip values"""
    tick = mt5.symbol_info_tick(symbol)
    symbol_info = get_cached_symbol_info()
    
    if not tick or not symbol_info:
        log_with_uuid("ERROR", "Failed to get tick or symbol info for TP/SL calculation")
        return None, None
        
    point = symbol_info.point
    pip_multiplier = 0.1 / point
    sl_distance = stop_loss_pips * pip_multiplier
    tp_distance = take_profit_pips * pip_multiplier
    
    if order_type == mt5.ORDER_TYPE_BUY:
        price = tick.ask
        sl_price = price - sl_distance * point
        tp_price = price + tp_distance * point
    else:
        price = tick.bid
        sl_price = price + sl_distance * point
        tp_price = price - tp_distance * point
        
    digits = symbol_info.digits
    sl_price = round(sl_price, digits)
    tp_price = round(tp_price, digits)
    
    log_with_uuid("INFO", f"Fixed TP/SL: Type={order_type}, SL={sl_price} ({stop_loss_pips} pips), TP={tp_price} ({take_profit_pips} pips)")
    return sl_price, tp_price

def handle_order_request(request, attempt_count=5, action_name=""):
    """Generic function to handle order requests with retry logic"""
    _uuid = log_with_uuid("INFO", f"Processing {action_name} request")
    
    for attempt in range(attempt_count):
        if not check_connection_health():
            log_with_uuid("WARNING", f"Connection issue before order attempt {attempt+1}/{attempt_count}")
            time.sleep(2)
            continue
            
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            log_with_uuid("INFO", f"{action_name} executed successfully, ticket: {result.order}")
            return result
            
        # Handle specific error codes
        if result:
            if result.retcode == mt5.TRADE_RETCODE_INVALID_PRICE:
                log_with_uuid("WARNING", f"Invalid price, rechecking current price for {symbol}")
                new_tick = mt5.symbol_info_tick(symbol)
                if new_tick:
                    if request["type"] in [mt5.ORDER_TYPE_BUY, mt5.ORDER_TYPE_BUY_LIMIT, mt5.ORDER_TYPE_BUY_STOP]:
                        request["price"] = new_tick.ask
                    else:
                        request["price"] = new_tick.bid
                        
            elif result.retcode == mt5.TRADE_RETCODE_INVALID_STOPS:
                log_with_uuid("WARNING", f"Invalid stops, recalculating SL/TP")
                symbol_info = get_cached_symbol_info()
                if not symbol_info:
                    log_with_uuid("ERROR", "Can't adjust stops: symbol info unavailable")
                    time.sleep(1)
                    continue
                    
                buffer = 5 * symbol_info.point
                if "sl" in request and "tp" in request:
                    if request["type"] == mt5.ORDER_TYPE_BUY:
                        request["sl"] = request["sl"] - buffer if request["sl"] > 0 else 0
                        request["tp"] = request["tp"] + buffer if request["tp"] > 0 else 0
                    else:
                        request["sl"] = request["sl"] + buffer if request["sl"] > 0 else 0
                        request["tp"] = request["tp"] - buffer if request["tp"] > 0 else 0
                        
            elif result.retcode == mt5.TRADE_RETCODE_TRADE_DISABLED:
                log_with_uuid("WARNING", "Trading disabled, waiting to retry...")
                time.sleep(5)
                continue
                
            log_with_uuid("WARNING", f"{action_name} failed, error code: {result.retcode}, attempt {attempt+1}/{attempt_count}")
        else:
            log_with_uuid("WARNING", f"{action_name} failed, no result, attempt {attempt+1}/{attempt_count}")
            
        if attempt < attempt_count - 1:
            time.sleep(1)
            
    log_with_uuid("ERROR", f"All attempts for {action_name} failed")
    return None

def place_order(order_type):
    """Place orders with fixed TP/SL with improved error handling and retry logic"""
    order_type_name = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
    _uuid = log_with_uuid("INFO", f"Beginning {order_type_name} order placement")
    
    # Check existing positions first
    existing_positions = get_positions(order_type)
    existing_tp_sl_count = sum(1 for pos in existing_positions if pos.tp != 0 and pos.sl != 0)
    
    if existing_tp_sl_count >= tp_sl_trade_count:
        log_with_uuid("INFO", f"Already have {existing_tp_sl_count} {order_type_name} positions with TP/SL. Not opening new ones.")
        return True
        
    positions_to_open = tp_sl_trade_count - existing_tp_sl_count
    log_with_uuid("INFO", f"Opening {positions_to_open} new {order_type_name} positions with TP/SL")
    
    # Get current price information with more robust retry and validation
    tick = None
    for attempt in range(5):  # Increased retry attempts
        if not check_connection_health():
            log_with_uuid("WARNING", "Connection issue before getting tick data")
            time.sleep(2)
            continue
            
        tick = mt5.symbol_info_tick(symbol)
        if tick and tick.bid > 0 and tick.ask > 0:  # Validate tick data
            break
        log_with_uuid("WARNING", f"Invalid tick data received, attempt {attempt+1}/5")
        time.sleep(1)
        
    if not tick or tick.bid <= 0 or tick.ask <= 0:
        log_with_uuid("ERROR", f"Failed to get valid tick info for {symbol} after multiple attempts")
        return False
        
    price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
    sl_price, tp_price = get_fixed_tp_sl(order_type)
    
    if sl_price is None or tp_price is None:
        log_with_uuid("ERROR", "Failed to calculate fixed TP/SL")
        return False
        
    # Track orders for this batch
    successful_orders = []
    failed_orders = 0
    
    # Open positions with TP/SL
    for i in range(positions_to_open):
        volume = lot_size1
        
        # Get fresh price for each order to reduce rejections
        fresh_tick = mt5.symbol_info_tick(symbol)
        if fresh_tick and fresh_tick.bid > 0 and fresh_tick.ask > 0:
            current_price = fresh_tick.ask if order_type == mt5.ORDER_TYPE_BUY else fresh_tick.bid
        else:
            current_price = price  # Fall back to original price if refresh fails
            
        request_with_tp_sl = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": current_price,
            "tp": tp_price,
            "deviation": 10,
            "magic": 234000,
            "comment": f"EMA Crossover with TP/SL #{i+1} - {_uuid}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Check broker minimum distance requirements for SL/TP
        symbol_info = get_cached_symbol_info()
        if symbol_info:
            # Add minimum distance check and adjustment
            stops_level = symbol_info.trade_stops_level
            if stops_level > 0:
                point = symbol_info.point
                if order_type == mt5.ORDER_TYPE_BUY:
                    min_sl = current_price - stops_level * point
                    min_tp = current_price + stops_level * point
                    if sl_price > min_sl:
                        request_with_tp_sl["sl"] = min_sl
                    if tp_price < min_tp:
                        request_with_tp_sl["tp"] = min_tp
                else:
                    min_sl = current_price + stops_level * point
                    min_tp = current_price - stops_level * point
                    if sl_price < min_sl:
                        request_with_tp_sl["sl"] = min_sl
                    if tp_price > min_tp:
                        request_with_tp_sl["tp"] = min_tp
        
        result = handle_order_request(
            request_with_tp_sl, 
            attempt_count=5, 
            action_name=f"{order_type_name} order with TP/SL #{i+1}"
        )
        
        if result:
            successful_orders.append(result.order)
        else:
            failed_orders += 1
            
        if i < positions_to_open - 1:
            time.sleep(0.5)
            
    # Check if we need to open a position without TP/SL
    positions_without_tp_sl = [pos for pos in get_positions(order_type) if pos.tp == 0 and pos.sl == 0]
    
    if not positions_without_tp_sl:
        # Get fresh price
        fresh_tick = mt5.symbol_info_tick(symbol)
        if fresh_tick and fresh_tick.bid > 0 and fresh_tick.ask > 0:
            price = fresh_tick.ask if order_type == mt5.ORDER_TYPE_BUY else fresh_tick.bid
            
        request_without_tp_sl = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot_size2,
            "type": order_type,
            "price": price,
            "deviation": 10,
            "magic": 234000,
            "comment": f"EMA Crossover without TP/SL - {_uuid}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = handle_order_request(
            request_without_tp_sl, 
            attempt_count=3, 
            action_name=f"{order_type_name} order without TP/SL"
        )
        
        if result:
            successful_orders.append(result.order)
        else:
            failed_orders += 1
    else:
        log_with_uuid("INFO", f"{order_type_name} position without TP/SL already exists. Not opening another.")
        
    # Update active orders tracking
    key = "buy" if order_type == mt5.ORDER_TYPE_BUY else "sell"
    active_orders[key].extend(successful_orders)
    
    if failed_orders == 0 and len(successful_orders) > 0:
        success_status = "FULL SUCCESS"
    elif len(successful_orders) > 0:
        success_status = "PARTIAL SUCCESS"
    else:
        success_status = "FAILURE"
        
    log_with_uuid("INFO", f"{order_type_name} order placement completed with status: {success_status} ({len(successful_orders)} succeeded, {failed_orders} failed)")
    return len(successful_orders) > 0  # Return true if at least one order succeeded

def place_order_buy():
    """Place BUY orders with fixed TP/SL"""
    return place_order(mt5.ORDER_TYPE_BUY)

def place_order_sell():
    """Place SELL orders with fixed TP/SL"""
    return place_order(mt5.ORDER_TYPE_SELL)

def get_market_data():
    """Get the latest market data and calculate EMAs"""
    _uuid = log_with_uuid("INFO", "Fetching market data")
    
    for attempt in range(3):
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 300)
        count = len(rates) if rates is not None else 0
        
        if rates is not None and len(rates) >= 201:
            log_with_uuid("INFO", f"Retrieved {count} bars successfully")
            
            # Create dataframe and calculate EMAs
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Calculate all EMAs at once
            ema_periods = [5, 8, 13, 50, 200]
            for period in ema_periods:
                df[f'EMA_{period}'] = compute_ema(df, period)
                
            # Validate calculated EMAs
            last_idx = len(df) - 1
            if pd.isna(df.loc[last_idx, 'EMA_200']):
                log_with_uuid("WARNING", "EMA_200 calculation resulted in NaN, data may be insufficient")
                continue
                
            return df
            
        log_with_uuid("WARNING", f"Failed to retrieve enough data (got {count}), attempt {attempt+1}/3")
        time.sleep(2)
        
    log_with_uuid("ERROR", f"Failed to retrieve market data after multiple attempts: {mt5.last_error()}")
    return None

def is_large_ema_inside_chart(df, price_range, idx=-2):
    """Determine if a large EMA is inside the price range of the chart"""
    try:
        ema_50 = df.loc[len(df) + idx, 'EMA_50']
        ema_200 = df.loc[len(df) + idx, 'EMA_200']
        
        recent_df = df.iloc[len(df) + idx - price_range:len(df) + idx + 1]
        highest_high = recent_df['high'].max()
        lowest_low = recent_df['low'].min()
        
        if lowest_low < ema_50 < highest_high or lowest_low < ema_200 < highest_high:
            return True
        return False
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in is_large_ema_inside_chart: {str(e)}")
        return False

def are_small_emas_very_close(df, idx=-2):
    """Determine if small EMAs (5, 8, 13) are very close to each other"""
    try:
        ema_5 = df.loc[len(df) + idx, 'EMA_5']
        ema_8 = df.loc[len(df) + idx, 'EMA_8']
        ema_13 = df.loc[len(df) + idx, 'EMA_13']
        
        symbol_info = get_cached_symbol_info()
        if not symbol_info:
            log_with_uuid("ERROR", "Failed to get symbol info")
            return False
            
        point = symbol_info.point
        pip_multiplier = 0.1 / point
        
        distances = [
            abs(ema_5 - ema_8) / (point * pip_multiplier),
            abs(ema_8 - ema_13) / (point * pip_multiplier),
            abs(ema_5 - ema_13) / (point * pip_multiplier)
        ]
        
        max_distance = max(distances)
        log_with_uuid("INFO", f"Maximum distance between small EMAs: {max_distance:.2f} pips (threshold: {small_ema_threshold_pips} pips)")
        
        return max_distance <= small_ema_threshold_pips
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in are_small_emas_very_close: {str(e)}")
        return False

def is_market_occasional(df, idx=-2):
    """Determine if market is in an 'Occasional' state"""
    try:
        ema_5 = df.loc[len(df) + idx, 'EMA_5']
        ema_8 = df.loc[len(df) + idx, 'EMA_8']
        ema_13 = df.loc[len(df) + idx, 'EMA_13']
        ema_50 = df.loc[len(df) + idx, 'EMA_50']
        ema_200 = df.loc[len(df) + idx, 'EMA_200']
        
        symbol_info = get_cached_symbol_info()
        if not symbol_info:
            log_with_uuid("ERROR", "Failed to get symbol info")
            return False, "unknown"
            
        point = symbol_info.point
        pip_multiplier = 0.1 / point
        
        # Check conditions for occasional market
        large_ema_inside = is_large_ema_inside_chart(df, 5, idx)
        small_emas_close = are_small_emas_very_close(df, idx)
        
        # Calculate distances between large and small EMAs
        distances = [
            abs(ema_50 - ema_5) / (point * pip_multiplier),
            abs(ema_50 - ema_8) / (point * pip_multiplier),
            abs(ema_50 - ema_13) / (point * pip_multiplier),
            abs(ema_200 - ema_5) / (point * pip_multiplier),
            abs(ema_200 - ema_8) / (point * pip_multiplier),
            abs(ema_200 - ema_13) / (point * pip_multiplier)
        ]
        
        min_distance = min(distances)
        emas_close = min_distance <= ema_threshold_pips
        
        log_with_uuid("INFO", f"Market state checks: Large EMA inside chart: {large_ema_inside}, Small EMAs close: {small_emas_close}, Large-Small EMAs close: {emas_close} ({min_distance:.2f} pips)")
        
        if large_ema_inside and (small_emas_close or emas_close):
            return True, "emas_convergence"
        return False, "normal"
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in is_market_occasional: {str(e)}")
        return False, "error"

def force_trend_detection(df, idx=-2):
    """Force trend detection even in occasional markets with enhanced robustness"""
    try:
        # Verify DataFrame structure and contents before accessing
        required_cols = ['EMA_5', 'EMA_8', 'EMA_13', 'EMA_50', 'EMA_200']
        for col in required_cols:
            if col not in df.columns:
                log_with_uuid("ERROR", f"Missing column {col} in DataFrame for trend detection")
                return "neutral"  # Default to neutral when data structure is invalid
        
        # Calculate actual index from the end of the dataframe
        row_idx = len(df) + idx
        # Check if we have enough data
        if row_idx < 0 or row_idx >= len(df):
            log_with_uuid("WARNING", f"Index {row_idx} out of bounds for DataFrame of length {len(df)}")
            return "neutral"
        
        # Check for NaN values in required columns
        for col in required_cols:
            if pd.isna(df.loc[row_idx, col]):
                log_with_uuid("WARNING", f"NaN value in {col} for trend detection")
                return "neutral"
        
        # Get EMA values
        ema_5 = df.loc[len(df) + idx, 'EMA_5']
        ema_8 = df.loc[len(df) + idx, 'EMA_8']
        ema_13 = df.loc[len(df) + idx, 'EMA_13']
        ema_50 = df.loc[len(df) + idx, 'EMA_50']
        ema_200 = df.loc[len(df) + idx, 'EMA_200']
        
        # Determine long term trend
        long_term = "bullish" if ema_50 > ema_200 else "bearish"
        
        # Calculate confirmation strength metrics
        long_term_spread = abs(ema_50 - ema_200) / ema_200 * 100  # Percentage difference
        
        # Determine short term trend with strength assessment
        short_term_pattern = (
            (ema_5 > ema_8 > ema_13, "bullish"),
            (ema_13 > ema_8 > ema_5, "bearish"),
            (ema_5 > ema_8 and ema_5 > ema_13, "weakly_bullish"),
            (ema_5 < ema_8 and ema_5 < ema_13, "weakly_bearish")
        )
        
        short_term = next((pattern[1] for pattern in short_term_pattern if pattern[0]), "neutral")
        
        # Calculate additional metrics for confidence
        dist_5_to_8 = abs(ema_5 - ema_8) / ema_8 * 100  # Percentage
        dist_5_to_13 = abs(ema_5 - ema_13) / ema_13 * 100  # Percentage
        
        # Strong agreement between short and long term
        if short_term in ["bullish", "weakly_bullish"] and long_term == "bullish":
            log_with_uuid("INFO", f"Strong bullish agreement (long-term spread: {long_term_spread:.2f}%, 5-8 EMA spread: {dist_5_to_8:.2f}%)")
            return "bullish"
            
        if short_term in ["bearish", "weakly_bearish"] and long_term == "bearish":
            log_with_uuid("INFO", f"Strong bearish agreement (long-term spread: {long_term_spread:.2f}%, 5-8 EMA spread: {dist_5_to_8:.2f}%)")
            return "bearish"
        
        # Calculate distances for conflict resolution
        dist_5_200 = abs(ema_5 - ema_200)
        dist_5_50 = abs(ema_5 - ema_50)
        
        # Strong short-term movement against long-term trend
        if (short_term == "bullish" and long_term == "bearish" and dist_5_to_8 > 0.2 and dist_5_to_13 > 0.3):
            log_with_uuid("INFO", f"Strong short-term bullish against long-term bearish (5-8: {dist_5_to_8:.2f}%, 5-13: {dist_5_to_13:.2f}%)")
            return "bullish"
            
        if (short_term == "bearish" and long_term == "bullish" and dist_5_to_8 > 0.2 and dist_5_to_13 > 0.3):
            log_with_uuid("INFO", f"Strong short-term bearish against long-term bullish (5-8: {dist_5_to_8:.2f}%, 5-13: {dist_5_to_13:.2f}%)")
            return "bearish"
        
        # If EMA5 is closer to the long-term EMAs, respect the long-term trend
        closeness_ratio = dist_5_200 / dist_5_50 if dist_5_50 != 0 else float('inf')
        if closeness_ratio < 1.5:
            log_with_uuid("INFO", f"Short-term EMAs aligning with long-term trend (closeness ratio: {closeness_ratio:.2f})")
            return long_term
        
        # Strong short-term signals
        if dist_5_to_8 > 0.1 and dist_5_to_13 > 0.15:
            if ema_5 > ema_8 and ema_5 > ema_13:
                return "bullish"
            elif ema_5 < ema_8 and ema_5 < ema_13:
                return "bearish"
        
        # Default fallback to long-term trend when in doubt
        log_with_uuid("INFO", f"Falling back to long-term trend: {long_term} (no strong short-term signals)")
        return long_term
        
    except Exception as e:
        log_with_uuid("ERROR", f"Error in force_trend_detection: {str(e)}")
        return "neutral"  # Default to neutral when errors occur

def detect_ema_crossing(df, idx=-1, prev_idx=-2):
    """Detect if EMAs have crossed between two consecutive candles"""
    try:
        # Current candle EMAs
        curr_ema_5 = df.loc[len(df) + idx, 'EMA_5']
        curr_ema_8 = df.loc[len(df) + idx, 'EMA_8']
        curr_ema_13 = df.loc[len(df) + idx, 'EMA_13']
        
        # Previous candle EMAs
        prev_ema_5 = df.loc[len(df) + prev_idx, 'EMA_5']
        prev_ema_8 = df.loc[len(df) + prev_idx, 'EMA_8']
        prev_ema_13 = df.loc[len(df) + prev_idx, 'EMA_13']
        
        # Check for bullish crossing (smaller EMAs cross above larger ones)
        bullish_cross = (
            (prev_ema_5 <= prev_ema_8 and curr_ema_5 > curr_ema_8) or
            (prev_ema_5 <= prev_ema_13 and curr_ema_5 > curr_ema_13) or
            (prev_ema_8 <= prev_ema_13 and curr_ema_8 > curr_ema_13)
        )
        
        # Check for bearish crossing (smaller EMAs cross below larger ones)
        bearish_cross = (
            (prev_ema_5 >= prev_ema_8 and curr_ema_5 < curr_ema_8) or
            (prev_ema_5 >= prev_ema_13 and curr_ema_5 < curr_ema_13) or
            (prev_ema_8 >= prev_ema_13 and curr_ema_8 < curr_ema_13)
        )
        
        if bullish_cross:
            return "bullish"
        elif bearish_cross:
            return "bearish"
        else:
            return "none"
            
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in detect_ema_crossing: {str(e)}")
        return "none"

def detect_ema_relationship(df, idx=-1):
    """Detect the current relationship between EMAs"""
    try:
        ema_5 = df.loc[len(df) + idx, 'EMA_5']
        ema_8 = df.loc[len(df) + idx, 'EMA_8']
        ema_13 = df.loc[len(df) + idx, 'EMA_13']
        
        if ema_5 > ema_8 > ema_13:
            return "bullish"
        elif ema_13 > ema_8 > ema_5:
            return "bearish"
        else:
            return "mixed"
            
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in detect_ema_relationship: {str(e)}")
        return "unknown"

def calculate_trade_metrics(df, idx=-1):
    """Calculate various trade metrics for decision making"""
    try:
        # Current candle data
        ema_5 = df.loc[len(df) + idx, 'EMA_5']
        ema_8 = df.loc[len(df) + idx, 'EMA_8']
        ema_13 = df.loc[len(df) + idx, 'EMA_13']
        ema_50 = df.loc[len(df) + idx, 'EMA_50']
        ema_200 = df.loc[len(df) + idx, 'EMA_200']
        
        # Get point value for pip calculations
        symbol_info = get_cached_symbol_info()
        if not symbol_info:
            return None
            
        point = symbol_info.point
        pip_multiplier = 0.1 / point
        
        # Calculate distances in pips
        dist_5_8_pips = abs(ema_5 - ema_8) / (point * pip_multiplier)
        dist_5_13_pips = abs(ema_5 - ema_13) / (point * pip_multiplier)
        dist_8_13_pips = abs(ema_8 - ema_13) / (point * pip_multiplier)
        dist_5_50_pips = abs(ema_5 - ema_50) / (point * pip_multiplier)
        dist_5_200_pips = abs(ema_5 - ema_200) / (point * pip_multiplier)
        
        # Check EMA5 slope by comparing with previous candles
        slope_window = 3
        if len(df) >= slope_window + 1:
            prev_values = [df.loc[len(df) - i, 'EMA_5'] for i in range(1, slope_window + 1)]
            avg_prev = sum(prev_values) / len(prev_values)
            slope_direction = "up" if ema_5 > avg_prev else "down"
        else:
            slope_direction = "unknown"
        
        metrics = {
            "dist_5_8_pips": dist_5_8_pips,
            "dist_5_13_pips": dist_5_13_pips,
            "dist_8_13_pips": dist_8_13_pips,
            "dist_5_50_pips": dist_5_50_pips,
            "dist_5_200_pips": dist_5_200_pips,
            "ema5_slope": slope_direction
        }
        
        log_with_uuid("INFO", f"Trade metrics: {metrics}")
        return metrics
        
    except (KeyError, IndexError) as e:
        log_with_uuid("ERROR", f"Error in calculate_trade_metrics: {str(e)}")
        return None

def process_order_queue():
    """Process the order queue to prevent race conditions with API throttling"""
    # Track API calls for rate limiting
    api_calls = []
    max_calls_per_minute = 100  # Adjust based on broker limits
    api_call_window = 60  # seconds
    
    while True:
        try:
            # Implement API rate limiting
            current_time = time.time()
            # Remove API calls older than the window
            api_calls = [timestamp for timestamp in api_calls if current_time - timestamp < api_call_window]
            
            # If we're at the rate limit, wait
            if len(api_calls) >= max_calls_per_minute:
                sleep_time = api_call_window - (current_time - api_calls[0]) + 1
                log_with_uuid("WARNING", f"API rate limit reached, throttling for {sleep_time:.2f} seconds")
                time.sleep(max(1, min(sleep_time, 10)))  # Sleep between 1 and 10 seconds
                continue
                
            # Check connection health periodically
            if not check_connection_health():
                log_with_uuid("WARNING", "Connection issue in order queue thread, reconnecting...")
                time.sleep(5)
                continue
                
            # Get order from queue with a timeout to prevent blocking forever
            try:
                operation = order_queue.get(timeout=1)
            except queue.Empty:
                # No orders, continue loop
                continue
                
            log_with_uuid("INFO", f"Processing queued operation: {operation.operation_type} (ID: {operation.id})")
            
            # Track this API call
            api_calls.append(current_time)
            
            if operation.operation_type == "buy":
                operation.result = place_order_buy()
            elif operation.operation_type == "sell":
                operation.result = place_order_sell()
            elif operation.operation_type == "close_buy":
                operation.result = close_all_buy_positions()
            elif operation.operation_type == "close_sell":
                operation.result = close_all_sell_positions()
            else:
                log_with_uuid("WARNING", f"Unknown operation type: {operation.operation_type}")
                operation.result = False
                
            operation.completed = True
            order_queue.task_done()
            
            # Add a small delay between operations to prevent overwhelming MT5
            # Dynamically adjust delay based on queue size
            queue_size = order_queue.qsize()
            if queue_size > 10:
                delay = 0.1  # Fast processing for large queues
            elif queue_size > 5:
                delay = 0.3  # Medium delay
            else:
                delay = 0.5  # Normal delay for small queues
                
            time.sleep(delay)
            
        except Exception as e:
            log_with_uuid("ERROR", f"Error in order queue thread: {str(e)}")
            time.sleep(1)

def queue_operation(operation_type, **kwargs):
    """Queue an order operation"""
    operation = OrderOperation(operation_type, **kwargs)
    order_queue.put(operation)
    log_with_uuid("INFO", f"Queued {operation_type} operation (ID: {operation.id})")
    return operation

def wait_for_operation(operation, timeout=60):
    """Wait for an operation to complete"""
    start_time = time.time()
    while not operation.completed and time.time() - start_time < timeout:
        time.sleep(0.5)
    
    if not operation.completed:
        log_with_uuid("WARNING", f"Operation {operation.id} timed out after {timeout} seconds")
        return False
    
    return operation.result

def implement_trading_strategy(df):
    """Implement the EMA crossover trading strategy"""
    global current_market_state, previous_ema_relation
    
    # Detect market state
    is_occasional, reason = is_market_occasional(df)
    if is_occasional:
        current_market_state = "occasional"
        log_with_uuid("INFO", f"Market is in OCCASIONAL state (reason: {reason})")
    else:
        current_market_state = "normal"
        log_with_uuid("INFO", "Market is in NORMAL state")
    
    # Get current EMA relationship
    current_ema_relation = detect_ema_relationship(df)
    log_with_uuid("INFO", f"Current EMA relationship: {current_ema_relation}")
    
    # Detect EMA crossings
    crossing = detect_ema_crossing(df)
    if crossing != "none":
        log_with_uuid("INFO", f"Detected {crossing} EMA crossing")
    
    # Calculate additional metrics
    metrics = calculate_trade_metrics(df)
    
    # Force trend detection even in occasional markets
    forced_trend = force_trend_detection(df)
    log_with_uuid("INFO", f"Forced trend detection: {forced_trend}")
    
    # Trading decisions
    if current_market_state == "occasional":
        # In occasional markets, we rely on forced trend and crossings
        if crossing == "bullish" and forced_trend == "bullish":
            log_with_uuid("INFO", "SIGNAL: Strong bullish in occasional market - Opening BUY positions")
            # Close any existing sell positions
            sell_close_op = queue_operation("close_sell")
            if wait_for_operation(sell_close_op):
                # Open buy positions
                buy_op = queue_operation("buy")
                wait_for_operation(buy_op)
                
        elif crossing == "bearish" and forced_trend == "bearish":
            log_with_uuid("INFO", "SIGNAL: Strong bearish in occasional market - Opening SELL positions")
            # Close any existing buy positions
            buy_close_op = queue_operation("close_buy")
            if wait_for_operation(buy_close_op):
                # Open sell positions
                sell_op = queue_operation("sell")
                wait_for_operation(sell_op)
                
        # In occasional markets without clear signal, don't open new positions
        
    else:  # Normal market
        # In normal markets, rely on EMA relationship and crossings
        if current_ema_relation == "bullish" or (crossing == "bullish" and previous_ema_relation != "bullish"):
            log_with_uuid("INFO", "SIGNAL: Bullish in normal market - Opening BUY positions")
            # Close any existing sell positions
            sell_close_op = queue_operation("close_sell")
            if wait_for_operation(sell_close_op):
                # Open buy positions
                buy_op = queue_operation("buy")
                wait_for_operation(buy_op)
                
        elif current_ema_relation == "bearish" or (crossing == "bearish" and previous_ema_relation != "bearish"):
            log_with_uuid("INFO", "SIGNAL: Bearish in normal market - Opening SELL positions")
            # Close any existing buy positions
            buy_close_op = queue_operation("close_buy")
            if wait_for_operation(buy_close_op):
                # Open sell positions
                sell_op = queue_operation("sell")
                wait_for_operation(sell_op)
    
    # Update previous EMA relation for next iteration
    previous_ema_relation = current_ema_relation

def calculate_system_health_metrics():
    """Calculate various system health metrics for monitoring"""
    try:
        # Check MT5 connection
        connection_status = "CONNECTED" if mt5.terminal_info() and mt5.terminal_info().connected else "DISCONNECTED"
        
        # Get account info
        account_info = mt5.account_info()
        if account_info:
            balance = account_info.balance
            equity = account_info.equity
            margin = account_info.margin
            free_margin = account_info.margin_free
            margin_level = account_info.margin_level if account_info.margin_level else 0
        else:
            balance = equity = margin = free_margin = margin_level = 0
        
        # Get positions count
        buy_positions = len(get_positions(mt5.ORDER_TYPE_BUY))
        sell_positions = len(get_positions(mt5.ORDER_TYPE_SELL))
        
        # Calculate queue backlog
        queue_size = order_queue.qsize()
        
        # Log health metrics
        log_with_uuid("INFO", f"HEALTH: Connection={connection_status}, Balance={balance:.2f}, Equity={equity:.2f}, "
                             f"Margin={margin:.2f}, Free Margin={free_margin:.2f}, Margin Level={margin_level:.2f}%, "
                             f"Positions: Buy={buy_positions}, Sell={sell_positions}, Queue Size={queue_size}")
        
        # Return alert level based on margin level
        if margin_level < 150:
            return "CRITICAL"
        elif margin_level < 200:
            return "WARNING"
        return "NORMAL"
        
    except Exception as e:
        log_with_uuid("ERROR", f"Error calculating health metrics: {str(e)}")
        return "ERROR"

def check_and_handle_risk():
    """Check risk levels and take appropriate actions with dynamic balance tracking"""
    try:
        # Get account info
        account_info = mt5.account_info()
        if not account_info:
            log_with_uuid("WARNING", "Failed to get account info for risk assessment")
            return False
            
        # Get persistent storage or initialize
        session_data_file = "session_data.json"
        import json
        import os
        
        try:
            if os.path.exists(session_data_file):
                with open(session_data_file, 'r') as f:
                    session_data = json.load(f)
            else:
                # First run, initialize with current balance
                session_data = {
                    "initial_balance": account_info.balance,
                    "max_balance": account_info.balance,
                    "last_check_time": time.time()
                }
                with open(session_data_file, 'w') as f:
                    json.dump(session_data, f)
        except Exception as e:
            log_with_uuid("WARNING", f"Error loading session data: {str(e)}. Using defaults.")
            session_data = {
                "initial_balance": account_info.balance,
                "max_balance": account_info.balance,
                "last_check_time": time.time()
            }
        
        # Update max balance if current equity is higher
        if account_info.equity > session_data["max_balance"]:
            session_data["max_balance"] = account_info.equity
            # Save updated max balance
            try:
                with open(session_data_file, 'w') as f:
                    json.dump(session_data, f)
            except Exception as e:
                log_with_uuid("WARNING", f"Error saving session data: {str(e)}")
        
        # Calculate drawdown from initial and max balance
        initial_balance = session_data["initial_balance"]
        max_balance = session_data["max_balance"]
        current_equity = account_info.equity
        
        # Calculate drawdowns
        drawdown_from_initial = (1 - current_equity / initial_balance) * 100 if initial_balance > 0 else 0
        drawdown_from_max = (1 - current_equity / max_balance) * 100 if max_balance > 0 else 0
        
        # Check margin level
        margin_level = account_info.margin_level if account_info.margin_level else 0
        
        # Log risk metrics
        log_with_uuid("INFO", f"RISK METRICS: Initial balance: {initial_balance:.2f}, Max balance: {max_balance:.2f}, " 
                        f"Current equity: {current_equity:.2f}, Drawdown from initial: {drawdown_from_initial:.2f}%, "
                        f"Drawdown from max: {drawdown_from_max:.2f}%, Margin level: {margin_level:.2f}%")
        
        # Critical risk conditions
        if margin_level < 150 or drawdown_from_initial > 25 or drawdown_from_max > 15:
            log_with_uuid("CRITICAL", f"RISK ALERT: Margin level ({margin_level:.2f}%) or drawdown ({drawdown_from_initial:.2f}% / {drawdown_from_max:.2f}%) "
                                    f"exceeds safety threshold. Closing all positions.")
            
            # Close all positions
            buy_close_op = queue_operation("close_buy")
            sell_close_op = queue_operation("close_sell")
            
            wait_for_operation(buy_close_op)
            wait_for_operation(sell_close_op)
            
            return False
            
        # Warning risk conditions
        if margin_level < 200 or drawdown_from_initial > 15 or drawdown_from_max > 10:
            log_with_uuid("WARNING", f"RISK WARNING: Margin level ({margin_level:.2f}%) or drawdown ({drawdown_from_initial:.2f}% / {drawdown_from_max:.2f}%) "
                                   f"approaching unsafe levels. Reducing exposure.")
            
            # Reduce exposure by closing some positions
            buy_positions = get_positions(mt5.ORDER_TYPE_BUY)
            sell_positions = get_positions(mt5.ORDER_TYPE_SELL)
            
            # If we have more than one position of either type, close some
            if len(buy_positions) > 1:
                positions_to_close = sorted(buy_positions, key=lambda p: p.profit)[:(len(buy_positions)//2)]
                for position in positions_to_close:
                    close_position(position)
                    
            if len(sell_positions) > 1:
                positions_to_close = sorted(sell_positions, key=lambda p: p.profit)[:(len(sell_positions)//2)]
                for position in positions_to_close:
                    close_position(position)
            
            return True
            
        return True
        
    except Exception as e:
        log_with_uuid("ERROR", f"Error in risk assessment: {str(e)}")
        return False
        
    except Exception as e:
        log_with_uuid("ERROR", f"Error in risk assessment: {str(e)}")
        return False

def main():
    """Main function to run the trading system"""
    log_with_uuid("INFO", "Starting EMA crossover trading system")
    
    # Initialize MT5 connection
    if not initialize_mt5():
        log_with_uuid("CRITICAL", "Failed to initialize MT5. Exiting.")
        return
    
    # Start order queue processing thread
    order_queue_thread = threading.Thread(target=process_order_queue, daemon=True)
    order_queue_thread.start()
    log_with_uuid("INFO", "Order queue processor thread started")
    
    # Convert timeframe enum to actual seconds
    timeframe_seconds = {
        mt5.TIMEFRAME_M1: 60,
        mt5.TIMEFRAME_M2: 120,
        mt5.TIMEFRAME_M3: 180,
        mt5.TIMEFRAME_M4: 240,
        mt5.TIMEFRAME_M5: 300,
        mt5.TIMEFRAME_M6: 360,
        mt5.TIMEFRAME_M10: 600,
        mt5.TIMEFRAME_M12: 720,
        mt5.TIMEFRAME_M15: 900,
        mt5.TIMEFRAME_M20: 1200,
        mt5.TIMEFRAME_M30: 1800,
        mt5.TIMEFRAME_H1: 3600,
        mt5.TIMEFRAME_H2: 7200,
        mt5.TIMEFRAME_H3: 10800,
        mt5.TIMEFRAME_H4: 14400,
        mt5.TIMEFRAME_H6: 21600,
        mt5.TIMEFRAME_H8: 28800,
        mt5.TIMEFRAME_H12: 43200,
        mt5.TIMEFRAME_D1: 86400,
        mt5.TIMEFRAME_W1: 604800,
        mt5.TIMEFRAME_MN1: 2592000
    }.get(timeframe, 900)  # Default to 15 minutes if timeframe not found
    
    # Variables for periodic operations
    last_health_check = 0
    health_check_interval = 300  # 5 minutes
    last_risk_check = 0
    risk_check_interval = 120  # 2 minutes
    
    # Main trading loop
    while True:
        try:
            # Get current time
            current_time = time.time()
            
            # Check connection health
            if not check_connection_health():
                log_with_uuid("WARNING", "MT5 connection issue detected. Waiting for reconnection.")
                time.sleep(10)
                continue
            
            # Fetch market data
            df = get_market_data()
            if df is None:
                log_with_uuid("WARNING", "Failed to get market data. Waiting to retry.")
                time.sleep(30)
                continue
            
            # Implement trading strategy
            implement_trading_strategy(df)
            
            # Perform periodic health check
            if current_time - last_health_check > health_check_interval:
                health_status = calculate_system_health_metrics()
                log_with_uuid("INFO", f"System health status: {health_status}")
                last_health_check = current_time
            
            # Perform periodic risk assessment
            if current_time - last_risk_check > risk_check_interval:
                check_and_handle_risk()
                last_risk_check = current_time
            
            # Wait before next iteration - using proper seconds value
            log_with_uuid("INFO", f"Trading cycle completed. Waiting for {timeframe_seconds} seconds until next cycle.")
            time.sleep(timeframe_seconds)  # Wait appropriate time based on timeframe
            
        except KeyboardInterrupt:
            log_with_uuid("INFO", "Keyboard interrupt detected. Shutting down gracefully.")
            break
            
        except Exception as e:
            log_with_uuid("ERROR", f"Error in main loop: {str(e)}")
            time.sleep(30)  # Wait longer after errors
    
    # Cleanup
    log_with_uuid("INFO", "Shutting down MT5 connection")
    mt5.shutdown()

if __name__ == "__main__":
    main()