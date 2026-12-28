# For Auto trade gold on MT5 using EMA crossover Strategy with advanced trade management

# imports 
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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
base_lot_size = 0.1          # Base lot size (safer starting point)
max_lot_size = 0.5          # Maximum allowed lot size
risk_percent = 1.0          # Risk per trade (1% of balance)
max_retries = 3             # Number of reconnection attempts
retry_delay = 10            # Seconds to wait between reconnection attempts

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

# ML model path
MODEL_PATH = 'trend_reversal_model.pkl'
SCALER_PATH = 'feature_scaler.pkl'
RETRAIN_INTERVAL_DAYS = 7  # Retrain model weekly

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
    
    # Get fresh market data for calculations
    df = get_market_data()
    if df is None:
        logging.error("Failed to get market data for order placement")
        return False
    
    # Calculate all technical indicators needed for lot size
    df['rsi'] = calculate_rsi(df, 14)
    df['atr'] = calculate_atr(df, 14)
    macd, signal, histogram = calculate_macd(df)
    df['macd'] = macd
    df['macd_signal'] = signal
    
    # Calculate safe lot size based on current market conditions
    lot_size = calculate_safe_lot_size(df, "bullish" if order_type == mt5.ORDER_TYPE_BUY else "bearish")
    
    # Get maximum safe number of trades
    max_safe_trades = get_max_safe_trades()
    
    # Check for existing positions
    existing_count = get_position_count(order_type)
    if existing_count >= max_safe_trades:
        message = f"Already have {existing_count} {order_type_name} positions. Not opening new ones."
        print(message)
        logging.info(message)
        return True
    
    positions_to_open = max_safe_trades - existing_count
    message = f"Opening {positions_to_open} new {order_type_name} positions with lot size {lot_size}"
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
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot_size,  # Using calculated safe lot size
            "type": order_type,
            "price": price,
            "tp": tp_price,
            "deviation": 10,
            "magic": 234000,
            "comment": f"EMA Crossover with TP #{i+1}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        print(f"Attempting to place {order_type_name} order #{i+1} with lot size {lot_size} at price: {price}, TP: {tp_price}")
        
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

def is_safe_to_trade(df, trend):
    """Enhanced safety checks before entering a trade"""
    # Calculate additional indicators
    macd, signal, histogram = calculate_macd(df)
    k, d = calculate_stochastic(df)
    
    # Get support/resistance levels
    support_levels, resistance_levels = identify_key_levels(df)
    current_price = df['close'].iloc[-1]
    price_at_extreme = is_price_at_extreme(current_price, support_levels, resistance_levels)
    
    # Check for divergence
    divergence = detect_divergence(df)
    
    # Check candle patterns
    has_reversal_pattern = check_candle_patterns(df)
    
    # Trend alignment checks
    ema_aligned = (
        (trend == "bullish" and 
         df['EMA_5'].iloc[-1] > df['EMA_8'].iloc[-1] > df['EMA_13'].iloc[-1] > df['EMA_50'].iloc[-1]) or
        (trend == "bearish" and 
         df['EMA_5'].iloc[-1] < df['EMA_8'].iloc[-1] < df['EMA_13'].iloc[-1] < df['EMA_50'].iloc[-1])
    )
    
    # MACD confirmation
    macd_aligned = (
        (trend == "bullish" and histogram.iloc[-1] > 0 and histogram.iloc[-1] > histogram.iloc[-2]) or
        (trend == "bearish" and histogram.iloc[-1] < 0 and histogram.iloc[-1] < histogram.iloc[-2])
    )
    
    # RSI confirmation (avoid overbought/oversold)
    rsi = df['rsi'].iloc[-1]
    rsi_safe = (
        (trend == "bullish" and 40 < rsi < 70) or
        (trend == "bearish" and 30 < rsi < 60)
    )
    
    # Stochastic confirmation
    stoch_safe = (
        (trend == "bullish" and k.iloc[-1] > d.iloc[-1] and k.iloc[-1] < 80) or
        (trend == "bearish" and k.iloc[-1] < d.iloc[-1] and k.iloc[-1] > 20)
    )
    
    # Volume confirmation
    volume_increasing = df['tick_volume'].iloc[-1] > df['tick_volume'].iloc[-2]
    
    # Prevent trading against strong divergence
    if divergence and divergence != trend:
        return False
        
    # Prevent trading at strong support/resistance
    if price_at_extreme:
        if (trend == "bullish" and price_at_extreme == "resistance") or \
           (trend == "bearish" and price_at_extreme == "support"):
            return False
    
    # Count confirming signals
    confirming_signals = sum([
        ema_aligned,
        macd_aligned,
        rsi_safe,
        stoch_safe,
        volume_increasing
    ])
    
    # Need at least 3 confirming signals and no strong reversal patterns
    return confirming_signals >= 3 and not has_reversal_pattern

def handle_market_transition(from_state, to_state, ema_5, ema_8, ema_13, ema_50, ema_200):
    """Enhanced market state transition handler with additional safety checks"""
    logging.info(f"Market state transition: {from_state} -> {to_state}")
    
    # Get fresh market data
    df = get_market_data()
    if df is None:
        logging.error("Failed to get market data for transition handling")
        return
        
    # Calculate volatility-based lot size
    current_lot_size = calculate_safe_lot_size(df)
    
    # Determine global trend
    global_trend = "bullish" if ema_50 > ema_200 else "bearish"
    
    # Handle transition logic with enhanced safety checks
    if from_state == "OCCASIONAL":
        logging.info("Coming out of OCCASIONAL market state")
        
        if to_state in ["BULLISH", "BULLISH_REVERSED"]:
            if is_safe_to_trade(df, "bullish"):
                logging.info(f"Opening BUY positions with lot size {current_lot_size}")
                place_order_buy()
        elif to_state in ["BEARISH", "BEARISH_REVERSED"]:
            if is_safe_to_trade(df, "bearish"):
                logging.info(f"Opening SELL positions with lot size {current_lot_size}")
                place_order_sell()
                
    elif (from_state in ["BULLISH", "BULLISH_REVERSED"] and 
          to_state in ["BEARISH", "BEARISH_REVERSED"]):
        logging.info("Trend reversal: BULLISH -> BEARISH")
        
        # Close all buy positions if global trend is also bearish
        if global_trend == "bearish":
            close_all_buy_positions()
        else:
            # Only close profitable positions if global trend differs
            close_profitable_positions_by_type(mt5.ORDER_TYPE_BUY)
        
        # Only open new positions if safe
        if is_safe_to_trade(df, "bearish"):
            logging.info(f"Opening SELL positions with lot size {current_lot_size}")
            place_order_sell()
            
    elif (from_state in ["BEARISH", "BEARISH_REVERSED"] and 
          to_state in ["BULLISH", "BULLISH_REVERSED"]):
        logging.info("Trend reversal: BEARISH -> BULLISH")
        
        # Close all sell positions if global trend is also bullish
        if global_trend == "bullish":
            close_all_sell_positions()
        else:
            # Only close profitable positions if global trend differs
            close_profitable_positions_by_type(mt5.ORDER_TYPE_SELL)
        
        # Only open new positions if safe
        if is_safe_to_trade(df, "bullish"):
            logging.info(f"Opening BUY positions with lot size {current_lot_size}")
            place_order_buy()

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

def are_positions_in_profit(position_type):
    """Check if positions of a specific type are in profit"""
    positions = get_positions(position_type)
    if not positions:
        return False
    
    # Get current tick data
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        logging.error("Failed to get tick data")
        return False
    
    # Check if positions are in profit
    for pos in positions:
        if position_type == mt5.ORDER_TYPE_BUY:
            if tick.bid <= pos.price_open:  # BUY position is not in profit
                return False
        else:  # SELL position
            if tick.ask >= pos.price_open:  # SELL position is not in profit
                return False
    
    return True  # All positions are in profit

def close_profitable_positions_by_type(position_type):
    """Close only positions that are in profit"""
    positions = get_positions(position_type)
    if not positions:
        position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
        logging.info(f"No {position_type_name} positions to close")
        return True
    
    # Get current tick data
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        logging.error("Failed to get tick data")
        return False
    
    success = True
    positions_to_close = []
    
    # Filter positions that are in profit
    for pos in positions:
        if position_type == mt5.ORDER_TYPE_BUY:
            if tick.bid > pos.price_open:  # BUY position is in profit
                positions_to_close.append(pos)
        else:  # SELL position
            if tick.ask < pos.price_open:  # SELL position is in profit
                positions_to_close.append(pos)
    
    if not positions_to_close:
        position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
        logging.info(f"No profitable {position_type_name} positions to close")
        return True
    
    position_type_name = "BUY" if position_type == mt5.ORDER_TYPE_BUY else "SELL"
    logging.info(f"Closing {len(positions_to_close)} profitable {position_type_name} positions")
    
    positions_to_close = sorted(positions_to_close, key=lambda p: p.volume, reverse=True)
    for position in positions_to_close:
        if not close_position(position):
            success = False
    
    return success

def calculate_macd(df):
    """Calculate MACD indicator for trend confirmation"""
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

def calculate_stochastic(df, k_period=14, d_period=3):
    """Calculate Stochastic Oscillator for overbought/oversold conditions"""
    low_min = df['low'].rolling(window=k_period).min()
    high_max = df['high'].rolling(window=k_period).max()
    k = 100 * ((df['close'] - low_min) / (high_max - low_min))
    d = k.rolling(window=d_period).mean()
    return k, d

def detect_divergence(df, lookback=10):
    """Detect regular and hidden divergence patterns"""
    rsi = df['rsi'].iloc[-lookback:]
    price = df['close'].iloc[-lookback:]
    
    # Regular bearish divergence
    if price.iloc[-1] > price.iloc[-2] and rsi.iloc[-1] < rsi.iloc[-2]:
        if price.max() == price.iloc[-1] and rsi.max() != rsi.iloc[-1]:
            return "bearish"
    
    # Regular bullish divergence
    if price.iloc[-1] < price.iloc[-2] and rsi.iloc[-1] > rsi.iloc[-2]:
        if price.min() == price.iloc[-1] and rsi.min() != rsi.iloc[-1]:
            return "bullish"
            
    return None

def identify_key_levels(df, n_bars=20):
    """Identify key support and resistance levels"""
    highs = df['high'].rolling(window=n_bars, center=True).max()
    lows = df['low'].rolling(window=n_bars, center=True).min()
    
    resistance_levels = []
    support_levels = []
    
    for i in range(len(df)-n_bars, len(df)):
        if df['high'].iloc[i] == highs.iloc[i]:
            resistance_levels.append(df['high'].iloc[i])
        if df['low'].iloc[i] == lows.iloc[i]:
            support_levels.append(df['low'].iloc[i])
    
    return sorted(set(support_levels)), sorted(set(resistance_levels))

def is_price_at_extreme(price, support_levels, resistance_levels, buffer_pips=10):
    """Check if price is near key support/resistance levels"""
    for level in support_levels:
        if abs(price - level) <= buffer_pips * 0.0001:
            return "support"
    for level in resistance_levels:
        if abs(price - level) <= buffer_pips * 0.0001:
            return "resistance"
    return None

def calculate_safe_lot_size(df, trend="bullish"):
    """Calculate safe lot size based on account balance, volatility, and trend strength"""
    try:
        # Get account info
        account_info = mt5.account_info()
        if not account_info:
            logging.error("Failed to get account info")
            return base_lot_size
            
        balance = account_info.balance
        
        # Calculate position size based on risk percentage
        risk_amount = balance * (risk_percent / 100)
        
        # Get current ATR for volatility adjustment
        current_atr = df['atr'].iloc[-1]
        avg_atr = df['atr'].rolling(window=20).mean().iloc[-1]
        volatility_ratio = current_atr / avg_atr
        
        # Get trend strength
        macd = df['macd'].iloc[-1]
        signal = df['macd_signal'].iloc[-1]
        rsi = df['rsi'].iloc[-1]
        
        # Base lot calculation
        lot = base_lot_size
        
        # Adjust for volatility
        if volatility_ratio > 1.5:  # High volatility
            lot *= 0.5  # Reduce size in high volatility
        elif volatility_ratio < 0.7:  # Low volatility
            lot *= 1.2  # Slightly increase in low volatility
            
        # Adjust for trend strength
        trend_strength = 1.0
        if trend == "bullish":
            if macd > signal and 40 < rsi < 60:  # Strong trend, good RSI
                trend_strength = 1.2
            elif rsi > 70:  # Overbought
                trend_strength = 0.5
        else:  # bearish
            if macd < signal and 40 < rsi < 60:  # Strong trend, good RSI
                trend_strength = 1.2
            elif rsi < 30:  # Oversold
                trend_strength = 0.5
                
        lot *= trend_strength
        
        # Ensure lot size doesn't exceed maximum
        lot = min(lot, max_lot_size)
        
        # Round to 2 decimal places
        lot = round(lot, 2)
        
        logging.info(f"Calculated lot size: {lot} (Volatility ratio: {volatility_ratio:.2f}, Trend strength: {trend_strength:.2f})")
        return lot
        
    except Exception as e:
        logging.error(f"Error calculating lot size: {e}")
        return base_lot_size

def get_max_safe_trades():
    """Calculate maximum number of simultaneous trades based on account equity"""
    account_info = mt5.account_info()
    if not account_info:
        return tp_trade_count
        
    equity = account_info.equity
    
    # More conservative position count based on equity
    if equity < 1000:
        return 1
    elif equity < 5000:
        return 2
    elif equity < 10000:
        return 3
    else:
        return tp_trade_count

def check_candle_patterns(df, idx=-1):
    """Identify basic candlestick patterns"""
    open_price = df['open'].iloc[idx]
    close = df['close'].iloc[idx]
    high = df['high'].iloc[idx]
    low = df['low'].iloc[idx]
    
    body = abs(open_price - close)
    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low
    
    # Hammer or Shooting Star
    if body * 3 < upper_wick or body * 3 < lower_wick:
        return True
    
    # Engulfing pattern
    prev_open = df['open'].iloc[idx-1]
    prev_close = df['close'].iloc[idx-1]
    if (close > open_price > prev_close > prev_open) or (open_price < close < prev_open < prev_close):
        return True
        
    return False

class TrendPredictor:
    """Class for predicting large trend reversals using XGBoost"""
    
    def __init__(self, symbol, timeframe):
        self.symbol = symbol
        self.timeframe = timeframe
        self.model = None
        self.scaler = None
        self.features = None
        self.last_training_time = None
        self.load_or_train_model()
    
    def load_or_train_model(self):
        """Load existing model if available, otherwise train a new one"""
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                self.model = joblib.load(MODEL_PATH)
                self.scaler = joblib.load(SCALER_PATH)
                model_stats = os.stat(MODEL_PATH)
                self.last_training_time = datetime.fromtimestamp(model_stats.st_mtime)
                logging.info(f"Loaded existing trend prediction model, last trained: {self.last_training_time}")
                return True
            except Exception as e:
                logging.error(f"Error loading model: {e}")
        
        # Train new model if loading fails or no model exists
        logging.info("Training new trend prediction model")
        self.train_model()
        return True
    
    def prepare_features(self, df, predict_window=10):
        """Prepare features and target for model training"""
        # Calculate technical indicators
        df['rsi'] = calculate_rsi(df, 14)
        df['atr'] = calculate_atr(df, 14)
        
        # Add momentum and volatility features
        df['ema5_slope'] = df['EMA_5'].diff(3) / df['EMA_5'].shift(3)
        df['ema13_slope'] = df['EMA_13'].diff(5) / df['EMA_13'].shift(5)
        df['ema50_slope'] = df['EMA_50'].diff(10) / df['EMA_50'].shift(10)
        
        # Distance between EMAs
        df['ema5_ema50_dist'] = (df['EMA_5'] - df['EMA_50']) / df['EMA_50']
        df['ema50_ema200_dist'] = (df['EMA_50'] - df['EMA_200']) / df['EMA_200']
        
        # Price momentum
        df['price_momentum'] = df['close'].pct_change(5)
        df['volume_change'] = df['tick_volume'].pct_change(5)
        
        # Create target: will the large trend (EMA50 vs EMA200) reverse in next N bars?
        current_relation = df['EMA_50'] > df['EMA_200']
        future_relation = df['EMA_50'].shift(-predict_window) > df['EMA_200'].shift(-predict_window)
        df['trend_will_reverse'] = (current_relation != future_relation).astype(int)
        
        # Drop rows with NaN values
        df.dropna(inplace=True)
        
        # Select features and target
        features = ['rsi', 'atr', 'ema5_slope', 'ema13_slope', 'ema50_slope', 
                    'ema5_ema50_dist', 'ema50_ema200_dist', 'price_momentum', 'volume_change']
        self.features = features
        
        X = df[features]
        y = df['trend_will_reverse']
        
        return X, y
    
    def train_model(self, predict_window=10):
        """Train the XGBoost model to predict trend reversals"""
        try:
            # Get historical data (more bars for training)
            rates = mt5.copy_rates_from_pos(self.symbol, self.timeframe, 0, 1000)
            if rates is None or len(rates) < 500:
                logging.error("Not enough historical data for model training")
                return False
                
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Calculate EMAs
            ema_periods = [5, 8, 13, 50, 200]
            for period in ema_periods:
                df[f'EMA_{period}'] = compute_ema(df, period)
                
            X, y = self.prepare_features(df, predict_window)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
            
            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train XGBoost model
            self.model = xgb.XGBClassifier(
                learning_rate=0.05,
                max_depth=6,
                n_estimators=100,
                subsample=0.8,
                colsample_bytree=0.8,
                objective='binary:logistic',
                random_state=42
            )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            logging.info(f"Model training results - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
            
            # Save the model and scaler
            joblib.dump(self.model, MODEL_PATH)
            joblib.dump(self.scaler, SCALER_PATH)
            self.last_training_time = datetime.now()
            
            return True
            
        except Exception as e:
            logging.error(f"Error training model: {e}")
            return False
    
    def should_retrain(self):
        """Check if model should be retrained based on time elapsed"""
        if not self.last_training_time:
            return True
        
        days_since_training = (datetime.now() - self.last_training_time).days
        return days_since_training >= RETRAIN_INTERVAL_DAYS
    
    def predict_reversal(self, df):
        """Predict if a trend reversal is likely based on current market conditions"""
        if self.model is None or self.should_retrain():
            logging.info("Model requires training/retraining")
            self.train_model()
            
        if self.model is None:
            logging.error("No trained model available for prediction")
            return False, 0.0
        
        try:
            # Prepare features
            df = df.copy()
            
            # Calculate features if not already present
            if 'rsi' not in df.columns:
                df['rsi'] = calculate_rsi(df, 14)
            if 'atr' not in df.columns:
                df['atr'] = calculate_atr(df, 14)
            
            # Add additional features
            df['ema5_slope'] = df['EMA_5'].diff(3) / df['EMA_5'].shift(3)
            df['ema13_slope'] = df['EMA_13'].diff(5) / df['EMA_13'].shift(5)
            df['ema50_slope'] = df['EMA_50'].diff(10) / df['EMA_50'].shift(10)
            df['ema5_ema50_dist'] = (df['EMA_5'] - df['EMA_50']) / df['EMA_50']
            df['ema50_ema200_dist'] = (df['EMA_50'] - df['EMA_200']) / df['EMA_200']
            df['price_momentum'] = df['close'].pct_change(5)
            df['volume_change'] = df['tick_volume'].pct_change(5)
            
            # Get latest complete row without NaNs
            latest_idx = -1
            while latest_idx >= -len(df):
                if not df.iloc[latest_idx][self.features].isna().any():
                    break
                latest_idx -= 1
            
            if latest_idx < -len(df):
                logging.error("Could not find valid data for prediction")
                return False, 0.0
                
            # Extract current features
            current_features = df.iloc[latest_idx][self.features].values.reshape(1, -1)
            
            # Scale features
            scaled_features = self.scaler.transform(current_features)
            
            # Get prediction and probability
            prediction = self.model.predict(scaled_features)[0]
            probability = self.model.predict_proba(scaled_features)[0][1]  # Probability of reversal
            
            return bool(prediction), probability
            
        except Exception as e:
            logging.error(f"Error making prediction: {e}")
            return False, 0.0

def main_trading_loop():
    """Main trading loop with enhanced strategy logic and safety measures"""
    global current_market_state, previous_ema_relation
    
    print("\n=================================================")
    print("=== Starting Enhanced EMA Trading Strategy v9 ===")
    print("=================================================\n")
    
    if not initialize_mt5():
        print("Could not initialize MT5. Exiting.")
        logging.critical("Could not initialize MT5. Exiting.")
        return
        
    print("MT5 initialized successfully")
    print("Starting main trading loop\n")
    
    # Initialize trend predictor
    trend_predictor = TrendPredictor(symbol, timeframe)
    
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
            
            if current_time - last_data_time > data_refresh_interval or df_cache is None:
                print("Retrieving fresh market data...")
                df = get_market_data()
                if df is None:
                    print("Failed to get market data, waiting 30 seconds")
                    logging.error("Failed to get market data")
                    time.sleep(30)
                    continue
                
                # Calculate all technical indicators
                df['rsi'] = calculate_rsi(df, 14)
                df['atr'] = calculate_atr(df, 14)
                macd, signal, histogram = calculate_macd(df)
                df['macd'] = macd
                df['macd_signal'] = signal
                df['macd_hist'] = histogram
                k, d = calculate_stochastic(df)
                df['stoch_k'] = k
                df['stoch_d'] = d
                
                df_cache = df
                last_data_time = current_time
                
                # Get latest EMAs and indicators
                ema_5 = df.iloc[-2]['EMA_5']
                ema_8 = df.iloc[-2]['EMA_8']
                ema_13 = df.iloc[-2]['EMA_13']
                ema_50 = df.iloc[-2]['EMA_50']
                ema_200 = df.iloc[-2]['EMA_200']
                
                print(f"Current EMAs - 5: {ema_5:.2f}, 8: {ema_8:.2f}, 13: {ema_13:.2f}, 50: {ema_50:.2f}, 200: {ema_200:.2f}")
                
                # Get support/resistance levels
                support_levels, resistance_levels = identify_key_levels(df)
                print("\nKey Levels:")
                print(f"Support: {[round(level, 2) for level in support_levels]}")
                print(f"Resistance: {[round(level, 2) for level in resistance_levels]}")
                
                # Check for divergence
                divergence = detect_divergence(df)
                if divergence:
                    print(f"⚠️ {divergence.upper()} divergence detected!")
                
                # Determine global trend
                global_trend = "bullish" if ema_50 > ema_200 else "bearish"
                print(f"Global trend: {global_trend.upper()}")
                
                # Use ML model to predict potential trend reversal
                will_reverse, reversal_prob = trend_predictor.predict_reversal(df)
                if will_reverse:
                    print(f"⚠️ ML MODEL PREDICTS TREND REVERSAL! Probability: {reversal_prob:.2%}")
                    if reversal_prob > 0.7:  # High probability reversal
                        print("HIGH PROBABILITY REVERSAL - Closing all positions!")
                        close_all_buy_positions()
                        close_all_sell_positions()
                
                # Detect major EMA crossover
                has_crossover, current_relation, crossover_type = detect_ema_crossover(ema_50, ema_200, previous_ema_relation)
                previous_ema_relation = current_relation
                
                if has_crossover:
                    print(f"MAJOR TREND CROSSOVER: {crossover_type.upper()}")
                    if crossover_type == "bullish":
                        close_all_sell_positions()
                    else:
                        close_all_buy_positions()
                
                # Check for occasional market
                is_occasional, reason = is_market_occasional(df)
                
                previous_market_state = current_market_state
                
                # Determine current market state with enhanced checks
                if is_occasional:
                    current_market_state = "OCCASIONAL"
                elif ema_5 > ema_8 > ema_13:
                    if is_safe_to_trade(df, "bullish"):
                        current_market_state = "BULLISH" if ema_13 > ema_50 else "BULLISH_REVERSED"
                    else:
                        current_market_state = "UNKNOWN"
                elif ema_13 > ema_8 > ema_5:
                    if is_safe_to_trade(df, "bearish"):
                        current_market_state = "BEARISH" if ema_13 < ema_50 else "BEARISH_REVERSED"
                    else:
                        current_market_state = "UNKNOWN"
                else:
                    current_market_state = "UNKNOWN"
                
                print(f"Market state: {previous_market_state} -> {current_market_state}")
                
                # Handle market state transitions with enhanced safety
                if previous_market_state != current_market_state:
                    handle_market_transition(previous_market_state, current_market_state, 
                                          ema_5, ema_8, ema_13, ema_50, ema_200)
                
                # Manage existing positions with enhanced safety
                if current_time - last_position_check > position_check_interval:
                    print("Performing position management check")
                    
                    # Check if positions are against current safe trend
                    if current_market_state in ["BULLISH", "BULLISH_REVERSED"]:
                        if not is_safe_to_trade(df, "bullish"):
                            print("Current BUY positions may be unsafe - checking for closure")
                            close_profitable_positions_by_type(mt5.ORDER_TYPE_BUY)
                    elif current_market_state in ["BEARISH", "BEARISH_REVERSED"]:
                        if not is_safe_to_trade(df, "bearish"):
                            print("Current SELL positions may be unsafe - checking for closure")
                            close_profitable_positions_by_type(mt5.ORDER_TYPE_SELL)
                    
                    log_positions_summary()
                    last_position_check = current_time
                
                # Log account information
                log_account_info()
            
            else:
                print(f"Using cached data (refresh in {int(data_refresh_interval - (current_time - last_data_time))} seconds)")
            
            time.sleep(5)
            print("------------------------------\n")
            
            # Memory management
            if current_time % 3600 < 10:
                print("Clearing memory cache...")
                import gc
                gc.collect()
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