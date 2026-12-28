import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import datetime
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
import logging
from typing import List, Dict, Any, Literal, Optional, Union
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.tools import StructuredTool

# Configure logging
logging.basicConfig(
    filename=f'trading_bot_{time.strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logger.addHandler(console)

# Initialize LLM
model = ChatOllama(model="llama3.2", temperature=0, format="json")

# MT5 Handler from mt5_trading_tool.py
class MT5Handler:
    def __init__(self):
        self.connected = False
        self.last_connection_check = 0
        self.connection_check_interval = 60
        
    def connect(self, login: int, password: str, server: str) -> Dict[str, Any]:
        logger.info(f"Attempting to connect to MT5: server={server}, login={login}")
        if mt5.initialize(login=login, password=password, server=server):
            info = mt5.terminal_info()
            if info is None:
                self.connected = False
                logger.error("Failed to get terminal info")
                return {"success": False, "message": "Connected but could not retrieve terminal info"}
            self.connected = True
            self.last_connection_check = time.time()
            logger.info(f"MT5 connected successfully")
            return {"success": True, "message": f"Connected to {server} as account {login}"}
        error = mt5.last_error()
        logger.error(f"MT5 initialization failed: {error}")
        return {"success": False, "message": f"Connection failed: {error}"}
    
    def check_connection(self) -> bool:
        current_time = time.time()
        if current_time - self.last_connection_check < self.connection_check_interval:
            return self.connected
        self.last_connection_check = current_time
        if not mt5.terminal_info():
            logger.warning("MT5 connection lost")
            self.connected = False
            return False
        self.connected = True
        return True
    
    def get_market_data(self, symbol: str, timeframe: int, bars: int = 300) -> Dict[str, Any]:
        if not self.check_connection():
            return {"success": False, "data": {}, "analysis": {}, "message": "Not connected to MT5"}
        tf_map = {1: mt5.TIMEFRAME_M1, 3: mt5.TIMEFRAME_M3, 5: mt5.TIMEFRAME_M5, 15: mt5.TIMEFRAME_M15}
        mt5_timeframe = tf_map.get(timeframe, mt5.TIMEFRAME_M15)
        rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, bars)
        if rates is None or len(rates) < 200:
            error = mt5.last_error()
            logger.error(f"Failed to retrieve market data: {error}")
            return {"success": False, "data": {}, "analysis": {}, "message": f"Failed to retrieve enough market data: {error}"}
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        for period in [5, 8, 13, 50, 200]:
            df[f'EMA_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        latest_idx = len(df) - 2
        latest_data = {
            "time": df['time'].iloc[latest_idx].strftime("%Y-%m-%d %H:%M:%S"),
            "close": float(df['close'].iloc[latest_idx]),
            "ema_5": float(df['EMA_5'].iloc[latest_idx]),
            "ema_8": float(df['EMA_8'].iloc[latest_idx]),
            "ema_13": float(df['EMA_13'].iloc[latest_idx]),
            "ema_50": float(df['EMA_50'].iloc[latest_idx]),
            "ema_200": float(df['EMA_200'].iloc[latest_idx])
        }
        ema_5 = latest_data["ema_5"]
        ema_8 = latest_data["ema_8"]
        ema_13 = latest_data["ema_13"]
        ema_50 = latest_data["ema_50"]
        ema_200 = latest_data["ema_200"]
        long_term_trend = "BULLISH" if ema_50 > ema_200 else "BEARISH"
        short_term_trend = "BULLISH" if ema_5 > ema_8 > ema_13 else ("BEARISH" if ema_13 > ema_8 > ema_5 else None)
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return {"success": False, "data": {}, "analysis": {}, "message": f"Failed to get symbol info for {symbol}"}
        point = symbol_info.point
        pip_multiplier = 0.1 / point
        ema_distance_pips = abs(ema_50 - ema_200) / (point * pip_multiplier)
        potential_crossover = ema_distance_pips < 25
        ema_distances = [abs(ema_5 - ema_8) / (point * pip_multiplier), abs(ema_8 - ema_13) / (point * pip_multiplier), abs(ema_5 - ema_13) / (point * pip_multiplier)]
        is_choppy = max(ema_distances) <= 10
        analysis = {
            "long_term_trend": long_term_trend,
            "short_term_trend": short_term_trend,
            "market_state": "OCCASIONAL" if is_choppy or potential_crossover else long_term_trend
        }
        return {"success": True, "data": latest_data, "analysis": analysis, "message": "Market data retrieved successfully"}
    
    def place_order(self, symbol: str, order_type: str, volume: float, use_tp_sl: bool = True, tp_pips: Optional[float] = 30, sl_pips: Optional[float] = 20) -> Dict[str, Any]:
        if not self.check_connection():
            return {"success": False, "order_id": None, "message": "Not connected to MT5"}
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return {"success": False, "order_id": None, "message": f"Failed to get symbol info for {symbol}"}
        mt5_order_type = mt5.ORDER_TYPE_BUY if order_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
        for attempt in range(3):
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                return {"success": False, "order_id": None, "message": f"Failed to get tick data for {symbol}"}
            price = tick.ask if mt5_order_type == mt5.ORDER_TYPE_BUY else tick.bid
            digits = symbol_info.digits
            tp_price = sl_price = None
            if use_tp_sl and tp_pips and sl_pips:
                point = symbol_info.point
                pip_multiplier = 0.1 / point
                tp_distance = tp_pips * pip_multiplier * point
                sl_distance = sl_pips * pip_multiplier * point
                if mt5_order_type == mt5.ORDER_TYPE_BUY:
                    tp_price = round(price + tp_distance, digits)
                    sl_price = round(price - sl_distance, digits)
                else:
                    tp_price = round(price - tp_distance, digits)
                    sl_price = round(price + sl_distance, digits)
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": volume,
                "type": mt5_order_type,
                "price": price,
                "deviation": 10,
                "magic": 234000,
                "comment": f"{'BUY' if mt5_order_type == mt5.ORDER_TYPE_BUY else 'SELL'} by Bot",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            if use_tp_sl and tp_price and sl_price:
                request["tp"] = tp_price
                request["sl"] = sl_price
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"Order placed successfully, ticket: {result.order}")
                return {"success": True, "order_id": result.order, "message": f"Order placed at {price}"}
            elif result and result.retcode == mt5.TRADE_RETCODE_REQUOTE:
                logger.warning(f"Requote error, attempt {attempt+1}/3")
                if attempt < 2:
                    time.sleep(1)
            else:
                logger.warning(f"Failed to place order, attempt {attempt+1}/3")
                if attempt < 2:
                    time.sleep(1)
        return {"success": False, "order_id": None, "message": "Failed to place order after 3 attempts"}
    
    def close_positions(self, symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
        if not self.check_connection():
            return {"success": False, "closed_count": 0, "message": "Not connected to MT5"}
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            error_code = mt5.last_error()
            if error_code == 0:
                return {"success": True, "closed_count": 0, "message": f"No positions found for {symbol}"}
            logger.error(f"Failed to get positions, error code: {error_code}")
            return {"success": False, "closed_count": 0, "message": f"Failed to get positions, error code: {error_code}"}
        if position_type:
            mt5_position_type = mt5.ORDER_TYPE_BUY if position_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
            positions = [pos for pos in positions if pos.type == mt5_position_type]
        if not positions:
            return {"success": True, "closed_count": 0, "message": f"No matching positions found for {symbol}"}
        closed_count = failed_count = 0
        for position in positions:
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                logger.error("No tick data; cannot close position")
                failed_count += 1
                continue
            close_type = mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = tick.bid if position.type == mt5.ORDER_TYPE_BUY else tick.ask
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "position": position.ticket,
                "volume": position.volume,
                "type": close_type,
                "price": price,
                "deviation": 10,
                "magic": 234000,
                "comment": "Close by Bot",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            for attempt in range(3):
                result = mt5.order_send(request)
                if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                    logger.info(f"Successfully closed position #{position.ticket}")
                    closed_count += 1
                    break
                if result and result.retcode == mt5.TRADE_RETCODE_INVALID_ORDER:
                    logger.warning(f"Position #{position.ticket} already closed")
                    closed_count += 1
                    break
                logger.warning(f"Failed to close position #{position.ticket}, attempt {attempt+1}/3")
                if attempt < 2:
                    time.sleep(1)
            else:
                failed_count += 1
        return {"success": failed_count == 0, "closed_count": closed_count, "message": f"Closed {closed_count} positions"}
    
    def get_positions(self, symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
        if not self.check_connection():
            return {"success": False, "positions": [], "message": "Not connected to MT5"}
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            error_code = mt5.last_error()
            if error_code == 0:
                return {"success": True, "positions": [], "message": f"No positions found for {symbol}"}
            logger.error(f"Failed to get positions, error code: {error_code}")
            return {"success": False, "positions": [], "message": f"Failed to get positions, error code: {error_code}"}
        if position_type:
            mt5_position_type = mt5.ORDER_TYPE_BUY if position_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
            positions = [pos for pos in positions if pos.type == mt5_position_type]
        positions_data = [
            {
                "ticket": pos.ticket,
                "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": pos.volume,
                "open_price": pos.price_open,
                "current_price": pos.price_current,
                "profit": pos.profit,
                "sl": pos.sl,
                "tp": pos.tp
            } for pos in positions
        ]
        return {"success": True, "positions": positions_data, "message": f"Found {len(positions_data)} positions"}

mt5_handler = MT5Handler()

# Tools
connect_mt5_tool = StructuredTool.from_function(
    name="connect_mt5",
    func=mt5_handler.connect,
    description="Connect to MetaTrader 5 terminal",
    args_schema=type("MT5ConnectionInput", (BaseModel,), {"login": int, "password": str, "server": str}),
    return_direct=True
)
get_market_data_tool = StructuredTool.from_function(
    name="get_market_data",
    func=mt5_handler.get_market_data,
    description="Get market data and indicators",
    args_schema=type("MarketDataInput", (BaseModel,), {"symbol": str, "timeframe": int, "bars": int}),
    return_direct=True
)
place_order_tool = StructuredTool.from_function(
    name="place_order",
    func=mt5_handler.place_order,
    description="Place a market order",
    args_schema=type("TradeOrderInput", (BaseModel,), {"symbol": str, "order_type": str, "volume": float, "use_tp_sl": bool, "tp_pips": Optional[float], "sl_pips": Optional[float]}),
    return_direct=True
)
close_positions_tool = StructuredTool.from_function(
    name="close_positions",
    func=mt5_handler.close_positions,
    description="Close open positions",
    args_schema=type("ClosePositionsInput", (BaseModel,), {"symbol": str, "position_type": Optional[str]}),
    return_direct=True
)
get_positions_tool = StructuredTool.from_function(
    name="get_positions",
    func=mt5_handler.get_positions,
    description="Get open positions",
    args_schema=type("GetPositionsInput", (BaseModel,), {"symbol": str, "position_type": Optional[str]}),
    return_direct=True
)

# Load ML Model from MLBot.py
try:
    ml_model = joblib.load('models/gold_trading_model.pkl')
    scaler = joblib.load('models/gold_trading_scaler.pkl')
    feature_columns = pd.read_csv('models/feature_columns.csv').iloc[:, 0].tolist()
    logger.info("ML model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load ML model: {e}")
    ml_model = scaler = feature_columns = None

# ML Functions from MLBot.py
def engineer_features(df):
    df_features = df.copy()
    df_features['body_size'] = abs(df['close'] - df['open'])
    df_features['candle_range'] = df['high'] - df['low']
    df_features['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
    df_features['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
    df_features['is_bullish'] = (df['close'] > df['open']).astype(int)
    df_features['body_to_range'] = df_features['body_size'] / df_features['candle_range'].replace(0, np.nan)
    df_features['prev_close'] = df['close'].shift(1)
    df_features['price_change'] = df['close'] - df_features['prev_close']
    df_features['price_change_pct'] = df_features['price_change'] / df_features['prev_close'] * 100
    df_features = df_features.fillna(0)
    return df_features

def prepare_ml_features(data):
    features_per_timeframe = {}
    for tf_name, df in data.items():
        df_features = engineer_features(df)
        features_per_timeframe[tf_name] = df_features
    main_df = features_per_timeframe['3min']
    X = main_df.drop(['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume'], axis=1, errors='ignore')
    for tf_name, df in features_per_timeframe.items():
        if tf_name != '3min':
            feature_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']]
            df_resampled = df[feature_cols].resample('3min').ffill()
            X = X.join(df_resampled, rsuffix=f'_{tf_name}')
    X = X.fillna(0)
    return X.iloc[-1:]

def get_ml_prediction(X):
    if ml_model is None or scaler is None or feature_columns is None:
        return "HOLD", 0.0
    try:
        for feature in feature_columns:
            if feature not in X.columns:
                X[feature] = 0
        X = X[feature_columns]
        X_scaled = scaler.transform(X)
        pred_proba = ml_model.predict_proba(X_scaled)[0]
        prediction = 1 if pred_proba[1] > 0.65 else (-1 if pred_proba[0] > 0.65 else 0)
        probability = max(pred_proba)
        signal = "BUY" if prediction == 1 else ("SELL" if prediction == -1 else "HOLD")
        return signal, probability
    except Exception as e:
        logger.error(f"ML prediction error: {e}")
        return "HOLD", 0.0

# EMA Functions from Auto_trade_v5.py
def get_ema_signal(df):
    idx = -2
    ema_5 = df['EMA_5'].iloc[idx]
    ema_8 = df['EMA_8'].iloc[idx]
    ema_13 = df['EMA_13'].iloc[idx]
    ema_50 = df['EMA_50'].iloc[idx]
    ema_200 = df['EMA_200'].iloc[idx]
    if ema_50 > ema_200:
        if ema_5 > ema_8 > ema_13:
            return "BUY"
        elif ema_13 > ema_8 > ema_5:
            return "SELL"
    elif ema_200 > ema_50:
        if ema_13 > ema_8 > ema_5:
            return "SELL"
        elif ema_5 > ema_8 > ema_13:
            return "BUY"
    return "HOLD"

def determine_market_state(df):
    idx = -2
    ema_5 = df['EMA_5'].iloc[idx]
    ema_8 = df['EMA_8'].iloc[idx]
    ema_13 = df['EMA_13'].iloc[idx]
    ema_50 = df['EMA_50'].iloc[idx]
    ema_200 = df['EMA_200'].iloc[idx]
    symbol_info = mt5.symbol_info("XAUUSD")
    point = symbol_info.point
    pip_multiplier = 0.1 / point
    ema_distances = [abs(ema_5 - ema_8) / (point * pip_multiplier), abs(ema_8 - ema_13) / (point * pip_multiplier), abs(ema_5 - ema_13) / (point * pip_multiplier)]
    is_choppy = max(ema_distances) <= 5
    if is_choppy:
        return "OCCASIONAL"
    if ema_50 > ema_200:
        if ema_5 > ema_8 > ema_13:
            return "BULLISH"
        elif ema_13 > ema_8 > ema_5:
            return "BULLISH_REVERSED"
        return "BULLISH_MIXED"
    elif ema_200 > ema_50:
        if ema_13 > ema_8 > ema_5:
            return "BEARISH"
        elif ema_5 > ema_8 > ema_13:
            return "BEARISH_REVERSED"
        return "BEARISH_MIXED"
    return "OCCASIONAL"

# Trading State
class TradingState(BaseModel):
    connected: bool = Field(default=False)
    symbol: str = Field(default="XAUUSD")
    timeframe: int = Field(default=15)
    market_state: str = Field(default="UNKNOWN")
    ema_signal: str = Field(default="HOLD")
    ml_signal: str = Field(default="HOLD")
    ml_probability: float = Field(default=0.0)
    trade_action: str = Field(default="HOLD")
    last_analysis_time: float = Field(default=0)
    last_action_time: float = Field(default=0)
    trade_count: int = Field(default=0)
    messages: List[Union[HumanMessage, AIMessage]] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True

# Workflow Nodes
def connect_to_mt5(state: TradingState) -> TradingState:
    login = 0
    password = "REDACTED"
    server = "MetaQuotes-Demo"
    logger.info(f"Attempting to connect to MT5: {server}")
    try:
        result = connect_mt5_tool.invoke({"login": login, "password": password, "server": server})
        logger.info(f"MT5 connection result: {result['success']}")
        return TradingState(**{**state.dict(), "connected": result["success"], "messages": state.messages + [AIMessage(content=f"MT5 Connection: {result['message']}")]})
    except Exception as e:
        logger.error(f"Error connecting to MT5: {str(e)}")
        return TradingState(**{**state.dict(), "connected": False, "messages": state.messages + [AIMessage(content=f"MT5 Connection failed: {str(e)}")]})
    
def analyze_market(state: TradingState) -> TradingState:
    if not state.connected:
        logger.warning("Cannot analyze market: Not connected to MT5")
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content="Cannot analyze market: Not connected to MT5")]})
    logger.info(f"Analyzing market for {state.symbol}")
    timeframes = {'3min': mt5.TIMEFRAME_M3, '5min': mt5.TIMEFRAME_M5, '15min': mt5.TIMEFRAME_M15}
    data = {}
    for tf_name, tf_const in timeframes.items():
        rates = mt5.copy_rates_from_pos(state.symbol, tf_const, 0, 300)
        if rates is not None:
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            data[tf_name] = df
    if not data:
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content="Failed to fetch market data")]})
    main_df = data['15min']
    for period in [5, 8, 13, 50, 200]:
        main_df[f'EMA_{period}'] = main_df['close'].ewm(span=period, adjust=False).mean()
    ema_signal = get_ema_signal(main_df)
    market_state = determine_market_state(main_df)
    features = prepare_ml_features(data)
    ml_signal, ml_probability = get_ml_prediction(features)
    message = f"Market Analysis:\n- Market State: {market_state}\n- EMA Signal: {ema_signal}\n- ML Signal: {ml_signal} (Prob: {ml_probability:.2f})"
    return TradingState(
        **{**state.dict(),
           "market_state": market_state,
           "ema_signal": ema_signal,
           "ml_signal": ml_signal,
           "ml_probability": ml_probability,
           "last_analysis_time": time.time(),
           "messages": state.messages + [AIMessage(content=message)]
        }
    )

def llm_decision(state: TradingState) -> TradingState:
    prompt = f"""
    You are an expert trading assistant. Decide whether to BUY, SELL, or HOLD for {state.symbol} based on:
    - Market state: {state.market_state}
    - EMA signal: {state.ema_signal}
    - ML prediction: {state.ml_signal} (probability: {state.ml_probability:.2f})
    Provide your decision (BUY, SELL, or HOLD) and brief reasoning.
    """
    try:
        response = model.invoke(prompt)
        decision_text = response.content.strip().upper()
        trade_action = "BUY" if "BUY" in decision_text else ("SELL" if "SELL" in decision_text else "HOLD")
        reasoning = response.content
    except Exception as e:
        trade_action = "HOLD"
        reasoning = f"Error in LLM decision: {str(e)}"
    messages = state.messages + [AIMessage(content=f"LLM Decision: {trade_action}\nReasoning: {reasoning}")]
    return TradingState(**{**state.dict(), "trade_action": trade_action, "messages": messages})

def check_positions(state: TradingState) -> TradingState:
    if not state.connected:
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content="Cannot check positions: Not connected to MT5")]})
    result = get_positions_tool.invoke({"symbol": state.symbol})
    if not result["success"]:
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content=f"Failed to check positions: {result['message']}")]})
    buy_positions = [p for p in result["positions"] if p["type"] == "BUY"]
    sell_positions = [p for p in result["positions"] if p["type"] == "SELL"]
    message = f"Open positions:\n- {len(buy_positions)} BUY\n- {len(sell_positions)} SELL\n"
    if state.trade_action == "BUY" and sell_positions:
        close_positions_tool.invoke({"symbol": state.symbol, "position_type": "SELL"})
        message += "Closed SELL positions due to BUY signal.\n"
    elif state.trade_action == "SELL" and buy_positions:
        close_positions_tool.invoke({"symbol": state.symbol, "position_type": "BUY"})
        message += "Closed BUY positions due to SELL signal.\n"
    return TradingState(**{**state.dict(), "last_action_time": time.time(), "messages": state.messages + [AIMessage(content=message)]})

def place_buy_order(state: TradingState) -> TradingState:
    if not state.connected:
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content="Cannot place buy order: Not connected to MT5")]})
    result = place_order_tool.invoke({"symbol": state.symbol, "order_type": "BUY", "volume": 0.25, "use_tp_sl": True, "tp_pips": 30, "sl_pips": 20})
    message = f"BUY order {'placed' if result['success'] else 'failed'}: {result['message']}"
    return TradingState(**{**state.dict(), "trade_count": state.trade_count + (1 if result["success"] else 0), "last_action_time": time.time(), "messages": state.messages + [AIMessage(content=message)]})

def place_sell_order(state: TradingState) -> TradingState:
    if not state.connected:
        return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content="Cannot place sell order: Not connected to MT5")]})
    result = place_order_tool.invoke({"symbol": state.symbol, "order_type": "SELL", "volume": 0.25, "use_tp_sl": True, "tp_pips": 30, "sl_pips": 20})
    message = f"SELL order {'placed' if result['success'] else 'failed'}: {result['message']}"
    return TradingState(**{**state.dict(), "trade_count": state.trade_count + (1 if result["success"] else 0), "last_action_time": time.time(), "messages": state.messages + [AIMessage(content=message)]})

def agent_response(state: TradingState) -> TradingState:
    prompt = f"""
    Trading status:
    - Connected: {'Yes' if state.connected else 'No'}
    - Symbol: {state.symbol}
    - Market state: {state.market_state}
    - EMA Signal: {state.ema_signal}
    - ML Signal: {state.ml_signal} (Prob: {state.ml_probability:.2f})
    - Trades: {state.trade_count}
    Assessment and recommendation?
    """
    try:
        response = model.invoke(prompt)
        agent_message = response.content
    except Exception as e:
        agent_message = f"Error in agent response: {str(e)}"
    return TradingState(**{**state.dict(), "messages": state.messages + [AIMessage(content=agent_message)]})

def trade_action_condition(state: TradingState) -> Literal["place_buy_order", "place_sell_order", "check_positions"]:
    if state.trade_action == "BUY":
        return "place_buy_order"
    elif state.trade_action == "SELL":
        return "place_sell_order"
    return "check_positions"

# Workflow
def main():
    workflow = StateGraph(TradingState)
    workflow.add_node("connect_to_mt5", connect_to_mt5)
    workflow.add_node("analyze_market", analyze_market)
    workflow.add_node("llm_decision", llm_decision)
    workflow.add_node("check_positions", check_positions)
    workflow.add_node("place_buy_order", place_buy_order)
    workflow.add_node("place_sell_order", place_sell_order)
    workflow.add_node("agent_response", agent_response)
    workflow.add_edge("connect_to_mt5", "analyze_market")
    workflow.add_edge("analyze_market", "llm_decision")
    workflow.add_conditional_edges("llm_decision", trade_action_condition, {"place_buy_order": "place_buy_order", "place_sell_order": "place_sell_order", "check_positions": "check_positions"})
    workflow.add_edge("place_buy_order", "check_positions")
    workflow.add_edge("place_sell_order", "check_positions")
    workflow.add_edge("check_positions", "agent_response")
    workflow.add_edge("agent_response", END)
    workflow.set_entry_point("connect_to_mt5")
    compiled_workflow = workflow.compile()
    try:
        config = {"recursion_limit": 100}
        for event in compiled_workflow.stream(TradingState(), config=config):
            if isinstance(event, dict):
                node_name = list(event.keys())[0] if event else "unknown"
                logger.info(f"Completed node: {node_name}")
                if node_name == "__end__":
                    logger.info("Workflow completed")
                    break
        logger.info("Trading bot completed execution")
    except Exception as e:
        logger.critical(f"Error in workflow: {str(e)}")

def run_trading_loop():
    while True:
        try:
            logger.info("Starting trading bot")
            main()
            time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Stopped by user")
            break
        except Exception as e:
            logger.critical(f"Critical error: {str(e)}")
            time.sleep(300)

if __name__ == "__main__":
    run_trading_loop()