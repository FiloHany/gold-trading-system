# For Auto trade gold on MT5 using EMA crossover Strategy with advanced trade management

# imports 
import MetaTrader5 as mt5
import pandas as pd
import time
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    filename=f'ema_trading_{datetime.now().strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# MT5 Connection Parameters
MT5_LOGIN = 0  # Your account login number
MT5_PASSWORD = "REDACTED"  # Your account password
MT5_SERVER = "MetaQuotes-Demo"  # Your broker server name

# Trading Parameters
symbol = "XAUUSD"             # For Gold, you might use "XAUUSD" or your broker's symbol naming
timeframe = mt5.TIMEFRAME_M15 # 15-minute timeframe
lot_size = 0.25               # Adjusted lot size for all trades
max_retries = 3               # Number of reconnection attempts
retry_delay = 10              # Seconds to wait between reconnection attempts

# ========== Take Profit Settings (in pips) ==========
take_profit_pips = 30        # 30 pips take profit

# ========== Number of TP trades to open simultaneously ==========
tp_trade_count = 4           # Number of trades to open with TP (max)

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

def initialize_mt5():
    """Initialize connection to MetaTrader 5 with retry logic"""
    for attempt in range(max_retries):
        print(f"Attempting to connect to MT5 (attempt {attempt+1}/{max_retries})")
        logging.info(f"Attempting to connect to MT5 (attempt {attempt+1}/{max_retries})")
        if mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER):
            info = mt5.terminal_info()
            if info is None:
                print("Failed to get terminal info after initialization")
                logging.error("Failed to get terminal info after initialization")
                continue
            print(f"MT5 connected successfully. Community: {info.community_account}, Connection: {info.connected}")
            logging.info(f"MT5 connected successfully. Community: {info.community_account}, Connection: {info.connected}")
            return True
        print(f"MT5 initialization failed: {mt5.last_error()}")
        logging.error(f"MT5 initialization failed: {mt5.last_error()}")
        if attempt < max_retries - 1:
            print(f"Retrying in {retry_delay} seconds…")
            logging.info(f"Retrying in {retry_delay} seconds…")
            time.sleep(retry_delay)
    print("Failed to connect to MT5 after multiple attempts. Exiting.")
    logging.critical("Failed to connect to MT5 after multiple attempts. Exiting.")
    return False

def check_connection_health():
    """Check if MT5 connection is still alive with caching for performance"""
    global last_connection_check
    current_time = time.time()
    if current_time - last_connection_check < connection_check_interval:
        return True
    last_connection_check = current_time
    if not mt5.terminal_info():
        logging.warning("MT5 connection lost. Attempting to reconnect...")
        return initialize_mt5()
    return True

def compute_ema(dataframe, period):
    """Compute the Exponential Moving Average for a given period using the 'close' column."""
    return dataframe['close'].ewm(span=period, adjust=False).mean()

def get_positions(position_type=None):
    """Get open positions with optional filtering by type"""
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        error_code = mt5.last_error()
        if error_code == 0:
            return []
        logging.error(f"Failed to get positions, error code: {error_code}")
        return []
    if position_type is not None:
        positions = [pos for pos in positions if pos.type == position_type]
    return positions

def get_position_count(position_type):
    """Count the number of open positions for a given type"""
    positions = get_positions(position_type)
    count = len(positions)
    position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
    print(f"Found {count} {position_type_name} positions")
    return count

def close_position(position):
    """Close a specific position with improved error handling"""
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        logging.error("No tick data; cannot close position")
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
        "comment": "Close by EMA signal change",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    for attempt in range(3):
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logging.info(f"Successfully closed position #{position.ticket}")
            return True
        if result and result.retcode == mt5.TRADE_RETCODE_INVALID_ORDER:
            logging.warning(f"Position #{position.ticket} already closed or doesn't exist")
            return True
        logging.warning(f"Failed to close position #{position.ticket}, error code: {result.retcode if result else 'No result'}, attempt {attempt+1}/3")
        time.sleep(1)
    logging.error(f"All attempts to close position #{position.ticket} failed")
    return False

def close_positions_by_type(position_type):
    """Close all positions of a specific type with efficient batch processing"""
    positions = get_positions(position_type)
    if not positions:
        logging.info(f"No {'BUY' if position_type == mt5.ORDER_TYPE_BUY else 'SELL'} positions to close")
        return True
    position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
    logging.info(f"Closing {len(positions)} {position_type_name} positions")
    success = True
    positions = sorted(positions, key=lambda p: p.volume, reverse=True)
    for position in positions:
        if not close_position(position):
            success = False
    return success

def close_all_buy_positions():
    """Close all open BUY positions"""
    success = close_positions_by_type(mt5.ORDER_TYPE_BUY)
    active_orders["buy"] = []
    return success

def close_all_sell_positions():
    """Close all open SELL positions"""
    success = close_positions_by_type(mt5.ORDER_TYPE_SELL)
    active_orders["sell"] = []
    return success

def get_fixed_tp(order_type):
    """Calculate fixed TP based on predefined pip values"""
    tick = mt5.symbol_info_tick(symbol)
    symbol_info = mt5.symbol_info(symbol)
    if not tick or not symbol_info:
        print("Failed to get tick or symbol info")
        logging.error("Failed to get tick or symbol info")
        return None
    point = symbol_info.point
    pip_multiplier = 0.1 / point
    tp_distance = take_profit_pips * pip_multiplier
    if order_type == mt5.ORDER_TYPE_BUY:
        price = tick.ask
        tp_price = price + tp_distance * point
    else:
        price = tick.bid
        tp_price = price - tp_distance * point
    digits = symbol_info.digits
    tp_price = round(tp_price, digits)
    
    order_type_name = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
    message = f"Fixed TP for {order_type_name}: TP={tp_price} ({take_profit_pips} pips)"
    print(message)
    logging.info(message)
    return tp_price

def place_order(order_type):
    """Place orders with fixed TP with improved error handling and retry logic"""
    order_type_name = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
    
    # Check for existing positions
    existing_count = get_position_count(order_type)
    if existing_count >= tp_trade_count:
        message = f"Already have {existing_count} {order_type_name} positions. Not opening new ones."
        print(message)
        logging.info(message)
        return True
    
    positions_to_open = tp_trade_count - existing_count
    message = f"Opening {positions_to_open} new {order_type_name} positions with TP"
    print(message)
    logging.info(message)
    
    tick = None
    for attempt in range(3):
        tick = mt5.symbol_info_tick(symbol)
        if tick:
            break
        time.sleep(1)
    
    if not tick:
        message = f"Failed to get tick info for {symbol} after multiple attempts"
        print(message)
        logging.error(message)
        return False
    
    price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
    tp_price = get_fixed_tp(order_type)
    if tp_price is None:
        message = "Failed to calculate fixed TP"
        print(message)
        logging.error(message)
        return False
    
    orders = []
    success = True
    for i in range(positions_to_open):
        volume = lot_size
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "tp": tp_price,
            "deviation": 10,
            "magic": 234000,
            "comment": f"EMA Crossover with TP #{i+1}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        print(f"Attempting to place {order_type_name} order #{i+1} with TP at price: {price}, TP: {tp_price}")
        
        for attempt in range(5):
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                message = f"{order_type_name} order with TP #{i+1} placed successfully, ticket: {result.order}"
                print(message)
                logging.info(message)
                orders.append(result.order)
                break
            elif result:
                if result.retcode == mt5.TRADE_RETCODE_INVALID_PRICE:
                    message = f"Invalid price, rechecking current price for {symbol}"
                    print(message)
                    logging.warning(message)
                    new_tick = mt5.symbol_info_tick(symbol)
                    if new_tick:
                        price = new_tick.ask if order_type == mt5.ORDER_TYPE_BUY else new_tick.bid
                        request["price"] = price
                        print(f"Updated price: {price}")
                elif result.retcode == mt5.TRADE_RETCODE_INVALID_STOPS:
                    message = f"Invalid stops, recalculating TP"
                    print(message)
                    logging.warning(message)
                    buffer = 5 * mt5.symbol_info(symbol).point
                    if order_type == mt5.ORDER_TYPE_BUY:
                        tp_price += buffer
                    else:
                        tp_price -= buffer
                    request["tp"] = tp_price
                    print(f"Updated TP: {tp_price}")
                else:
                    message = f"{order_type_name} order with TP #{i+1} failed, error code: {result.retcode}, attempt {attempt+1}/5"
                    print(message)
                    logging.warning(message)
            else:
                message = f"{order_type_name} order with TP #{i+1} failed, no result, attempt {attempt+1}/5"
                print(message)
                logging.warning(message)
            
            if attempt < 4:
                time.sleep(1)
        else:
            success = False
        
        if i < positions_to_open - 1:
            time.sleep(0.5)
    
    key = "buy" if order_type == mt5.ORDER_TYPE_BUY else "sell"
    active_orders[key].extend(orders)
    return success

def place_order_buy():
    """Place BUY orders with fixed TP"""
    return place_order(mt5.ORDER_TYPE_BUY)

def place_order_sell():
    """Place SELL orders with fixed TP"""
    return place_order(mt5.ORDER_TYPE_SELL)

def get_market_data():
    """Get the latest market data and calculate EMAs"""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 300)
    count = len(rates) if rates is not None else 0
    logging.info(f"Retrieved {count} bars")
    if rates is None or len(rates) < 201:
        logging.error(f"Failed to retrieve enough data, error: {mt5.last_error()}")
        return None
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    ema_periods = [5, 8, 13, 50, 200]
    for period in ema_periods:
        df[f'EMA_{period}'] = compute_ema(df, period)
    return df

def is_large_ema_inside_chart(df, price_range, idx=-2):
    """Determine if a large EMA is inside the price range of the chart"""
    ema_50 = df.loc[len(df) + idx, 'EMA_50']
    ema_200 = df.loc[len(df) + idx, 'EMA_200']
    recent_df = df.iloc[len(df) + idx - price_range:len(df) + idx + 1]
    highest_high = recent_df['high'].max()
    lowest_low = recent_df['low'].min()
    if lowest_low < ema_50 < highest_high or lowest_low < ema_200 < highest_high:
        return True
    return False

def are_small_emas_very_close(df, idx=-2):
    """Determine if small EMAs (5, 8, 13) are very close to each other"""
    ema_5 = df.loc[len(df) + idx, 'EMA_5']
    ema_8 = df.loc[len(df) + idx, 'EMA_8']
    ema_13 = df.loc[len(df) + idx, 'EMA_13']
    symbol_info = mt5.symbol_info(symbol)
    if not symbol_info:
        logging.error("Failed to get symbol info")
        return False
    point = symbol_info.point
    pip_multiplier = 0.1 / point
    distances = [
        abs(ema_5 - ema_8) / (point * pip_multiplier),
        abs(ema_8 - ema_13) / (point * pip_multiplier),
        abs(ema_5 - ema_13) / (point * pip_multiplier)
    ]
    max_distance = max(distances)
    logging.info(f"Maximum distance between small EMAs: {max_distance:.2f} pips (threshold: {small_ema_threshold_pips} pips)")
    return max_distance <= small_ema_threshold_pips

def is_market_occasional(df, idx=-2):
    """Determine if market is in an 'Occasional' state"""
    ema_5 = df.loc[len(df) + idx, 'EMA_5']
    ema_8 = df.loc[len(df) + idx, 'EMA_8']
    ema_13 = df.loc[len(df) + idx, 'EMA_13']
    ema_50 = df.loc[len(df) + idx, 'EMA_50']
    ema_200 = df.loc[len(df) + idx, 'EMA_200']
    symbol_info = mt5.symbol_info(symbol)
    if not symbol_info:
        logging.error("Failed to get symbol info")
        return False, "unknown"
    point = symbol_info.point
    pip_multiplier = 0.1 / point
    large_ema_inside = is_large_ema_inside_chart(df, 5, idx)
    small_emas_close = are_small_emas_very_close(df, idx)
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
    logging.info(f"Market state checks: Large EMA inside chart: {large_ema_inside}, Small EMAs close: {small_emas_close}, Large-Small EMAs close: {emas_close} ({min_distance:.2f} pips)")
    if large_ema_inside and (small_emas_close or emas_close):
        return True, "emas_convergence"
    return False, "normal"

def force_trend_detection(df, idx=-2):
    """Force trend detection even in occasional markets"""
    ema_5 = df.loc[len(df) + idx, 'EMA_5']
    ema_8 = df.loc[len(df) + idx, 'EMA_8']
    ema_13 = df.loc[len(df) + idx, 'EMA_13']
    ema_50 = df.loc[len(df) + idx, 'EMA_50']
    ema_200 = df.loc[len(df) + idx, 'EMA_200']
    
    # Check price action over last few candles for stronger trend confirmation
    recent_df = df.iloc[len(df) + idx - 5:len(df) + idx + 1]
    higher_highs = (recent_df['high'].diff() > 0).sum() >= 3
    higher_lows = (recent_df['low'].diff() > 0).sum() >= 3
    lower_highs = (recent_df['high'].diff() < 0).sum() >= 3
    lower_lows = (recent_df['low'].diff() < 0).sum() >= 3
    
    # Enhanced trend detection
    if ema_50 > ema_200:
        # Long-term bullish bias
        if ema_5 > ema_8 > ema_13 and (higher_highs or higher_lows):
            return "bullish"  # Strong bullish
        elif ema_13 > ema_8 > ema_5 and (lower_highs or lower_lows):
            return "bearish"  # Counter-trend bearish signal
        else:
            return "neutral_bullish"  # Neutral with bullish bias
    else:
        # Long-term bearish bias
        if ema_13 > ema_8 > ema_5 and (lower_highs or lower_lows):
            return "bearish"  # Strong bearish
        elif ema_5 > ema_8 > ema_13 and (higher_highs or higher_lows):
            return "bullish"  # Counter-trend bullish signal
        else:
            return "neutral_bearish"  # Neutral with bearish bias

# def manage_existing_positions():
#     """Efficiently manage existing positions"""
#     buy_positions = get_positions(mt5.ORDER_TYPE_BUY)
#     sell_positions = get_positions(mt5.ORDER_TYPE_SELL)
#     df = get_market_data()
#     if df is None:
#         logging.error("Failed to get market data for position management")
#         return
#     trend = force_trend_detection(df)
#     logging.info(f"Current forced trend detection: {trend.upper()}")
#     if "bearish" in trend and buy_positions:
#         logging.info(f"Trend is BEARISH but have {len(buy_positions)} BUY positions. Closing them.")
#         close_all_buy_positions()
#     if "bullish" in trend and sell_positions:
#         logging.info(f"Trend is BULLISH but have {len(sell_positions)} SELL positions. Closing them.")
#         close_all_sell_positions()
#     logging.info(f"Current positions - BUY: {len(buy_positions)}, SELL: {len(sell_positions)}")

def manage_existing_positions():
    """Manage existing positions based on global trend"""
    df = get_market_data()
    if df is None:
        logging.error("Failed to get market data for position management")
        return
    ema_50 = df.iloc[-2]['EMA_50']
    ema_200 = df.iloc[-2]['EMA_200']
    global_trend = "bullish" if ema_50 > ema_200 else "bearish"
    logging.info(f"Current global trend: {global_trend.upper()}")
    
    if global_trend == "bearish" and get_position_count(mt5.ORDER_TYPE_BUY) > 0:
        logging.info("Global trend is BEARISH - closing all BUY positions")
        close_all_buy_positions()
    if global_trend == "bullish" and get_position_count(mt5.ORDER_TYPE_SELL) > 0:
        logging.info("Global trend is BULLISH - closing all SELL positions")
        close_all_sell_positions()

# def handle_market_transition(from_state, to_state, ema_5, ema_8, ema_13, ema_50, ema_200):
#     """Handle market state transitions with improved logic"""
#     logging.info(f"Market state transition: {from_state} -> {to_state}")
#     if from_state == "OCCASIONAL":
#         logging.info("Coming out of OCCASIONAL market state")
#         manage_existing_positions()
#         if to_state == "BULLISH":
#             if ema_5 > ema_8 > ema_13 and ema_50 > ema_200:
#                 logging.info("Opening BUY positions after occasional market")
#                 place_order_buy()
#         elif to_state == "BEARISH":
#             if ema_13 > ema_8 > ema_5 and ema_200 > ema_50:
#                 logging.info("Opening SELL positions after occasional market")
#                 place_order_sell()
#     elif (from_state == "BULLISH" and to_state == "BEARISH") or (from_state == "BULLISH_REVERSED" and to_state == "BEARISH"):
#         logging.info("Major trend reversal: BULLISH -> BEARISH")
#         close_all_buy_positions()
#         place_order_sell()
#     elif (from_state == "BEARISH" and to_state == "BULLISH") or (from_state == "BEARISH_REVERSED" and to_state == "BULLISH"):
#         logging.info("Major trend reversal: BEARISH -> BULLISH")
#         close_all_sell_positions()
#         place_order_buy()

def handle_market_transition(from_state, to_state, ema_5, ema_8, ema_13, ema_50, ema_200):
    """Handle market state transitions with trend alignment logic"""
    logging.info(f"Market state transition: {from_state} -> {to_state}")
    
    # Determine global trend based on long-term EMAs
    global_trend = "bullish" if ema_50 > ema_200 else "bearish"
    logging.info(f"Global trend is {global_trend.upper()} (EMA50: {ema_50:.2f}, EMA200: {ema_200:.2f})")
    
    # Determine small trend based on short-term EMAs
    if ema_5 > ema_8 > ema_13:
        small_trend = "bullish"
    elif ema_13 > ema_8 > ema_5:
        small_trend = "bearish"
    else:
        small_trend = "mixed"
    logging.info(f"Small trend is {small_trend.upper()}")
    
    # Check if trends are aligned and small trend is not mixed
    if small_trend != global_trend or small_trend == "mixed":
        logging.info("Trends are not aligned or small trend is mixed. No action taken.")
        return
    
    # Trends are aligned; proceed with actions
    if global_trend == "bullish":
        # Close all sell positions
        if get_position_count(mt5.ORDER_TYPE_SELL) > 0:
            logging.info("Both trends are BULLISH - closing all SELL positions")
            close_all_sell_positions()
        
        # Open buy trades based on market state
        if from_state == "OCCASIONAL":
            logging.info("Opening BUY positions after occasional market (both trends bullish)")
            place_order_buy()
        elif (from_state == "BEARISH" and to_state == "BULLISH") or (from_state == "BEARISH_REVERSED" and to_state == "BULLISH"):
            logging.info("Opening BUY positions as state transitioned to BULLISH with both trends bullish")
            place_order_buy()
    
    elif global_trend == "bearish":
        # Close all buy positions
        if get_position_count(mt5.ORDER_TYPE_BUY) > 0:
            logging.info("Both trends are BEARISH - closing all BUY positions")
            close_all_buy_positions()
        
        # Open sell trades based on market state
        if from_state == "OCCASIONAL":
            logging.info("Opening SELL positions after occasional market (both trends bearish)")
            place_order_sell()
        elif (from_state == "BULLISH" and to_state == "BEARISH") or (from_state == "BULLISH_REVERSED" and to_state == "BEARISH"):
            logging.info("Opening SELL positions as state transitioned to BEARISH with both trends bearish")
            place_order_sell()


def log_account_info():
    """Log account balance and equity information"""
    account_info = mt5.account_info()
    if account_info:
        logging.info(f"Balance: {account_info.balance}, Equity: {account_info.equity}, Margin Level: {account_info.margin_level}%")
    else:
        logging.warning("Failed to get account info")

def log_positions_summary():
    """Log a summary of current open positions"""
    buy_positions = get_positions(mt5.ORDER_TYPE_BUY)
    sell_positions = get_positions(mt5.ORDER_TYPE_SELL)
    
    print("\n----- CURRENT POSITIONS SUMMARY -----")
    print(f"BUY: Total: {len(buy_positions)}")
    print(f"SELL: Total: {len(sell_positions)}")
    print("-------------------------------------\n")
    
    logging.info("Current positions:")
    logging.info(f"BUY: Total: {len(buy_positions)}")
    logging.info(f"SELL: Total: {len(sell_positions)}")
    
    # Print detailed information for each position
    print("\n----- DETAILED POSITION INFORMATION -----")
    for i, pos in enumerate(buy_positions + sell_positions):
        pos_type = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
        tp_status = "With TP" if pos.tp != 0 else "No TP"
        print(f"Position #{i+1}: Ticket: {pos.ticket}, Type: {pos_type}, Volume: {pos.volume}, Price: {pos.price_open}, {tp_status}")
        if pos.tp != 0:
            print(f"    TP: {pos.tp}, Profit at TP: {abs(pos.tp - pos.price_open)}")
    print("------------------------------------------\n")

def detect_ema_crossover(current_ema50, current_ema200, previous_relation):
    """Detect if EMA 50/200 crossover has occurred with improved precision"""
    current_relation = current_ema50 > current_ema200
    if previous_relation is None:
        return False, current_relation, None
    if current_relation != previous_relation:
        crossover_type = "bullish" if current_relation else "bearish"
        logging.info(f"EMA CROSSOVER: {crossover_type.upper()} - EMA50: {current_ema50:.2f}, EMA200: {current_ema200:.2f}")
        return True, current_relation, crossover_type
    return False, current_relation, None

def calculate_atr(df, period=14):
    """Calculate Average True Range for better entry/exit timing"""
    high = df['high']
    low = df['low']
    close = df['close'].shift(1)
    
    tr1 = high - low
    tr2 = abs(high - close)
    tr3 = abs(low - close)
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    
    return atr

def is_momentum_aligned(df, trend, idx=-2):
    """Check if momentum indicators confirm the trend"""
    # Calculate momentum indicators
    df['rsi'] = calculate_rsi(df, 14)
    df['atr'] = calculate_atr(df, 14)
    
    rsi = df.loc[len(df) + idx, 'rsi']
    
    if trend == "bullish":
        return rsi > 50 and rsi < 70  # Bullish but not overbought
    elif trend == "bearish":
        return rsi < 50 and rsi > 30  # Bearish but not oversold
    return False

def calculate_rsi(df, period=14):
    """Calculate Relative Strength Index for improved entries"""
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

# def main_trading_loop():
#     """Main trading loop with enhanced strategy logic"""
#     global current_market_state, previous_ema_relation
    
#     print("\n=================================================")
#     print("=== Starting Enhanced EMA Trading Strategy v6 ===")
#     print("=================================================\n")
    
#     if not initialize_mt5():
#         print("Could not initialize MT5. Exiting.")
#         logging.critical("Could not initialize MT5. Exiting.")
#         return
        
#     print("MT5 initialized successfully")
#     print("Starting main trading loop\n")
    
#     last_data_time = 0
#     data_refresh_interval = 30
#     df_cache = None
#     if current_market_state is None:
#         current_market_state = "UNKNOWN"
#         print(f"Initial market state: {current_market_state}")
#     last_position_check = 0
#     position_check_interval = 300
#     try:
#         while True:
#             if not check_connection_health():
#                 print("Connection health check failed, attempting reconnect")
#                 logging.error("Connection health check failed, attempting reconnect")
#                 if not initialize_mt5():
#                     print("Reconnection failed, waiting 60 seconds")
#                     logging.error("Reconnection failed, waiting 60 seconds")
#                     time.sleep(60)
#                     continue
            
#             print("\n----- NEW TRADING CYCLE -----")
#             current_time = time.time()
#             print(f"Current time: {datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S')}")
            
#             if current_time - last_position_check > position_check_interval:
#                 print("Performing periodic position management check")
#                 logging.info("Performing periodic position management check")
#                 manage_existing_positions()
#                 log_positions_summary()
#                 last_position_check = current_time
            
#             if current_time - last_data_time > data_refresh_interval or df_cache is None:
#                 print("Retrieving fresh market data...")
#                 df = get_market_data()
#                 if df is None:
#                     print("Failed to get market data, waiting 30 seconds")
#                     logging.error("Failed to get market data")
#                     time.sleep(30)
#                     continue
                
#                 # Calculate additional indicators
#                 df['rsi'] = calculate_rsi(df, 14)
#                 df['atr'] = calculate_atr(df, 14)
                
#                 df_cache = df
#                 last_data_time = current_time
                
#                 # Get latest EMAs
#                 # ema_5 = df.loc[len(df) - 2, 'EMA_5']
#                 # ema_8 = df.loc[len(df) - 2, 'EMA_8']
#                 # ema_13 = df.loc[len(df) - 2, 'EMA_13']
#                 # ema_50 = df.loc[len(df) - 2, 'EMA_50']
#                 # ema_200 = df.loc[len(df) - 2, 'EMA_200']
#                 ema_5 = df.iloc[-2]['EMA_5']
#                 ema_8 = df.iloc[-2]['EMA_8']
#                 ema_13 = df.iloc[-2]['EMA_13']
#                 ema_50 = df.iloc[-2]['EMA_50']
#                 ema_200 = df.iloc[-2]['EMA_200'] 
                
#                 print(f"Current EMAs - 5: {ema_5:.2f}, 8: {ema_8:.2f}, 13: {ema_13:.2f}, 50: {ema_50:.2f}, 200: {ema_200:.2f}")
#                 logging.info(f"Current EMAs - 5: {ema_5:.2f}, 8: {ema_8:.2f}, 13: {ema_13:.2f}, 50: {ema_50:.2f}, 200: {ema_200:.2f}")
                
#                 # Detect major EMA crossover
#                 has_crossover, current_relation, crossover_type = detect_ema_crossover(ema_50, ema_200, previous_ema_relation)
#                 previous_ema_relation = current_relation
                
#                 if has_crossover:
#                     print(f"MAJOR CROSSOVER DETECTED: {crossover_type.upper()}")
#                     logging.info(f"MAJOR CROSSOVER DETECTED: {crossover_type.upper()}")
                    
#                     if crossover_type == "bullish":
#                         print("Closing all SELL positions due to bullish crossover")
#                         close_all_sell_positions()
#                         print("Opening new BUY positions")
#                         place_order_buy()
#                     elif crossover_type == "bearish":
#                         print("Closing all BUY positions due to bearish crossover")
#                         close_all_buy_positions()
#                         print("Opening new SELL positions")
#                         place_order_sell()
                
#                 # Check for occasional market
#                 is_occasional, reason = is_market_occasional(df)
                
#                 previous_market_state = current_market_state
                
#                 # Determine current market state
#                 if is_occasional:
#                     current_market_state = "OCCASIONAL"
#                 elif ema_5 > ema_8 > ema_13:
#                     if ema_13 < ema_50 < ema_5:
#                         current_market_state = "BULLISH_REVERSED"
#                     else:
#                         current_market_state = "BULLISH"
#                 elif ema_13 > ema_8 > ema_5:
#                     if ema_5 < ema_50 < ema_13:
#                         current_market_state = "BEARISH_REVERSED"
#                     else:
#                         current_market_state = "BEARISH"
#                 else:
#                     current_market_state = "UNKNOWN"
                
#                 print(f"Market state: {previous_market_state} -> {current_market_state}")
#                 logging.info(f"Market state: {previous_market_state} -> {current_market_state}")
                
#                 if previous_market_state != current_market_state:
#                     handle_market_transition(previous_market_state, current_market_state, ema_5, ema_8, ema_13, ema_50, ema_200)
                
#                 # Extra checks for momentum alignment
#                 if current_market_state == "BULLISH" or current_market_state == "BULLISH_REVERSED":
#                     trend = "bullish"
#                     momentum_aligned = is_momentum_aligned(df, trend)
#                     print(f"Momentum aligned with bullish trend: {momentum_aligned}")
#                     logging.info(f"Momentum aligned with bullish trend: {momentum_aligned}")
                    
#                     if momentum_aligned and get_position_count(mt5.ORDER_TYPE_BUY) < tp_trade_count:
#                         print("Momentum confirms bullish trend, opening BUY positions")
#                         place_order_buy()
#                 elif current_market_state == "BEARISH" or current_market_state == "BEARISH_REVERSED":
#                     trend = "bearish"
#                     momentum_aligned = is_momentum_aligned(df, trend)
#                     print(f"Momentum aligned with bearish trend: {momentum_aligned}")
#                     logging.info(f"Momentum aligned with bearish trend: {momentum_aligned}")
                    
#                     if momentum_aligned and get_position_count(mt5.ORDER_TYPE_SELL) < tp_trade_count:
#                         print("Momentum confirms bearish trend, opening SELL positions")
#                         place_order_sell()
                
#                 # Log account information periodically
#                 log_account_info()
#                 log_positions_summary()
            
#             else:
#                 print(f"Using cached market data (refresh in {int(data_refresh_interval - (current_time - last_data_time))} seconds)")
            
#             time.sleep(5)
#             print("------------------------------\n")
#             if current_time % 3600 < 10:  # Clear cache roughly every hour
#                 print("Clearing memory cache...")
#                 import gc
#                 gc.collect()  # Force garbage collection
#                 df_cache = None
            
#     except KeyboardInterrupt:
#         print("\nTrading bot stopped by user")
#         logging.info("Trading bot stopped by user")
#     except Exception as e:
#         print(f"\nCritical error: {e}")
#         logging.critical(f"Critical error: {e}", exc_info=True)
#     finally:
#         print("Shutting down MT5 connection")
#         mt5.shutdown()
#         print("Trading bot stopped")
#         logging.info("Trading bot stopped, MT5 connection closed")

def main_trading_loop():
    """Main trading loop with enhanced strategy logic"""
    global current_market_state, previous_ema_relation
    
    print("\n=================================================")
    print("=== Starting Enhanced EMA Trading Strategy v6 ===")
    print("=================================================\n")
    
    if not initialize_mt5():
        print("Could not initialize MT5. Exiting.")
        logging.critical("Could not initialize MT5. Exiting.")
        return
        
    print("MT5 initialized successfully")
    print("Starting main trading loop\n")
    
    last_data_time = 0
    data_refresh_interval = 30
    df_cache = None
    if current_market_state is None:
        current_market_state = "UNKNOWN"
        print(f"Initial market state: {current_market_state}")
    last_position_check = 0
    position_check_interval = 300
    try:
        while True:
            if not check_connection_health():
                print("Connection health check failed, attempting reconnect")
                logging.error("Connection health check failed, attempting reconnect")
                if not initialize_mt5():
                    print("Reconnection failed, waiting 60 seconds")
                    logging.error("Reconnection failed, waiting 60 seconds")
                    time.sleep(60)
                    continue
            
            print("\n----- NEW TRADING CYCLE -----")
            current_time = time.time()
            print(f"Current time: {datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S')}")
            
            if current_time - last_position_check > position_check_interval:
                print("Performing periodic position management check")
                logging.info("Performing periodic position management check")
                manage_existing_positions()
                log_positions_summary()
                last_position_check = current_time
            
            if current_time - last_data_time > data_refresh_interval or df_cache is None:
                print("Retrieving fresh market data...")
                df = get_market_data()
                if df is None:
                    print("Failed to get market data, waiting 30 seconds")
                    logging.error("Failed to get market data")
                    time.sleep(30)
                    continue
                
                # Calculate additional indicators
                df['rsi'] = calculate_rsi(df, 14)
                df['atr'] = calculate_atr(df, 14)
                
                df_cache = df
                last_data_time = current_time
                
                # Get latest EMAs
                ema_5 = df.iloc[-2]['EMA_5']
                ema_8 = df.iloc[-2]['EMA_8']
                ema_13 = df.iloc[-2]['EMA_13']
                ema_50 = df.iloc[-2]['EMA_50']
                ema_200 = df.iloc[-2]['EMA_200'] 
                
                print(f"Current EMAs - 5: {ema_5:.2f}, 8: {ema_8:.2f}, 13: {ema_13:.2f}, 50: {ema_50:.2f}, 200: {ema_200:.2f}")
                logging.info(f"Current EMAs - 5: {ema_5:.2f}, 8: {ema_8:.2f}, 13: {ema_13:.2f}, 50: {ema_50:.2f}, 200: {ema_200:.2f}")
                
                # Determine global trend
                global_trend = "bullish" if ema_50 > ema_200 else "bearish"
                logging.info(f"Current global trend: {global_trend.upper()}")
                
                # Detect major EMA crossover for position closing
                has_crossover, current_relation, crossover_type = detect_ema_crossover(ema_50, ema_200, previous_ema_relation)
                previous_ema_relation = current_relation
                
                if has_crossover:
                    print(f"MAJOR CROSSOVER DETECTED: {crossover_type.upper()}")
                    logging.info(f"MAJOR CROSSOVER DETECTED: {crossover_type.upper()}")
                    
                    if crossover_type == "bullish":
                        print("Closing all SELL positions due to bullish crossover")
                        close_all_sell_positions()
                    elif crossover_type == "bearish":
                        print("Closing all BUY positions due to bearish crossover")
                        close_all_buy_positions()
                
                # Check for occasional market
                is_occasional, reason = is_market_occasional(df)
                
                previous_market_state = current_market_state
                
                # Determine current market state (small trend)
                if is_occasional:
                    current_market_state = "OCCASIONAL"
                elif ema_5 > ema_8 > ema_13:
                    if ema_13 < ema_50 < ema_5:
                        current_market_state = "BULLISH_REVERSED"
                    else:
                        current_market_state = "BULLISH"
                elif ema_13 > ema_8 > ema_5:
                    if ema_5 < ema_50 < ema_13:
                        current_market_state = "BEARISH_REVERSED"
                    else:
                        current_market_state = "BEARISH"
                else:
                    current_market_state = "UNKNOWN"
                
                print(f"Market state: {previous_market_state} -> {current_market_state}")
                logging.info(f"Market state: {previous_market_state} -> {current_market_state}")
                
                if previous_market_state != current_market_state:
                    handle_market_transition(previous_market_state, current_market_state, ema_5, ema_8, ema_13, ema_50, ema_200)
                
                # Trade opening logic with trend alignment
                if (current_market_state == "BULLISH" or current_market_state == "BULLISH_REVERSED") and global_trend == "bullish":
                    trend = "bullish"
                    momentum_aligned = is_momentum_aligned(df, trend)
                    print(f"Momentum aligned with bullish trend: {momentum_aligned}")
                    logging.info(f"Momentum aligned with bullish trend: {momentum_aligned}")
                    
                    if momentum_aligned and get_position_count(mt5.ORDER_TYPE_BUY) < tp_trade_count:
                        print("Both trends are bullish and momentum confirms, opening BUY positions")
                        place_order_buy()
                elif (current_market_state == "BEARISH" or current_market_state == "BEARISH_REVERSED") and global_trend == "bearish":
                    trend = "bearish"
                    momentum_aligned = is_momentum_aligned(df, trend)
                    print(f"Momentum aligned with bearish trend: {momentum_aligned}")
                    logging.info(f"Momentum aligned with bearish trend: {momentum_aligned}")
                    
                    if momentum_aligned and get_position_count(mt5.ORDER_TYPE_SELL) < tp_trade_count:
                        print("Both trends are bearish and momentum confirms, opening SELL positions")
                        place_order_sell()
                
                # Log account information periodically
                log_account_info()
                log_positions_summary()
            
            else:
                print(f"Using cached market data (refresh in {int(data_refresh_interval - (current_time - last_data_time))} seconds)")
            
            time.sleep(5)
            print("------------------------------\n")
            if current_time % 3600 < 10:  # Clear cache roughly every hour
                print("Clearing memory cache...")
                import gc
                gc.collect()  # Force garbage collection
                df_cache = None
            
    except KeyboardInterrupt:
        print("\nTrading bot stopped by user")
        logging.info("Trading bot stopped by user")
    except Exception as e:
        print(f"\nCritical error: {e}")
        logging.critical(f"Critical error: {e}", exc_info=True)
    finally:
        print("Shutting down MT5 connection")
        mt5.shutdown()
        print("Trading bot stopped")
        logging.info("Trading bot stopped, MT5 connection closed")
if __name__ == "__main__":
    main_trading_loop()