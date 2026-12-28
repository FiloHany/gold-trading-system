import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime
from typing import Optional, Dict, List, Any, Tuple
from langchain_core.tools import Tool
from pydantic import BaseModel, Field


# Update the import statement to include StructuredTool
from langchain_core.tools import Tool, StructuredTool

# Define input/output schemas for the tools
class MT5ConnectionInput(BaseModel):
    login: int = Field(description="MT5 account login number")
    password: str = Field(description="MT5 account password")
    server: str = Field(description="MT5 server name")

class MT5ConnectionOutput(BaseModel):
    success: bool = Field(description="Whether the connection was successful")
    message: str = Field(description="Status message or error details")

class MarketDataInput(BaseModel):
    symbol: str = Field(description="Symbol to get data for (e.g., 'XAUUSD')")
    timeframe: int = Field(description="Timeframe in minutes (e.g., 15 for M15)")
    bars: int = Field(default=300, description="Number of bars to retrieve")

class MarketDataOutput(BaseModel):
    success: bool = Field(description="Whether data retrieval was successful")
    data: Dict[str, List[float]] = Field(description="Market data including indicator values")
    analysis: Dict[str, Any] = Field(description="Analysis of market conditions")

class TradeOrderInput(BaseModel):
    symbol: str = Field(description="Symbol to trade (e.g., 'XAUUSD')")
    order_type: str = Field(description="Order type: 'BUY' or 'SELL'")
    volume: float = Field(description="Trading volume (lot size)")
    use_tp_sl: bool = Field(description="Whether to use take profit and stop loss")
    tp_pips: Optional[float] = Field(default=None, description="Take profit in pips")
    sl_pips: Optional[float] = Field(default=None, description="Stop loss in pips")

class TradeOrderOutput(BaseModel):
    success: bool = Field(description="Whether the order was placed successfully")
    order_id: Optional[int] = Field(default=None, description="Order ticket number if successful")
    message: str = Field(description="Status message or error details")

class ClosePositionsInput(BaseModel):
    symbol: str = Field(description="Symbol to close positions for")
    position_type: Optional[str] = Field(default=None, description="Position type to close: 'BUY', 'SELL', or None for all")

class ClosePositionsOutput(BaseModel):
    success: bool = Field(description="Whether positions were closed successfully")
    closed_count: int = Field(description="Number of positions closed")
    message: str = Field(description="Status message or error details")

class GetPositionsInput(BaseModel):
    symbol: str = Field(description="Symbol to get positions for")
    position_type: Optional[str] = Field(default=None, description="Position type: 'BUY', 'SELL', or None for all")

class GetPositionsOutput(BaseModel):
    success: bool = Field(description="Whether positions were retrieved successfully")
    positions: List[Dict[str, Any]] = Field(description="List of open positions")
    message: str = Field(description="Status message or error details")

# Main MT5 handler class
class MT5Handler:
    def __init__(self):
        self.connected = False
        self.last_connection_check = 0
        self.connection_check_interval = 60  # seconds
        self._setup_logging()
        
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            filename=f'mt5_trading_{datetime.now().strftime("%Y%m%d")}.log',
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("MT5Agent")
        # Add console handler for debugging
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        self.logger.addHandler(console)
        
    def connect(self, login: int, password: str, server: str) -> Dict[str, Any]:
        """Connect to MT5 terminal"""
        self.logger.info(f"Attempting to connect to MT5: server={server}, login={login}")
        
        if mt5.initialize(login=login, password=password, server=server):
            info = mt5.terminal_info()
            if info is None:
                self.connected = False
                self.logger.error("Failed to get terminal info after initialization")
                return {
                    "success": False,
                    "message": "Connected but could not retrieve terminal info"
                }
                
            self.connected = True
            self.last_connection_check = time.time()
            self.logger.info(f"MT5 connected successfully. Community: {info.community_account}, Connection: {info.connected}")
            return {
                "success": True,
                "message": f"Connected to {server} as account {login}"
            }
        else:
            error = mt5.last_error()
            self.logger.error(f"MT5 initialization failed: {error}")
            return {
                "success": False,
                "message": f"Connection failed: {error}"
            }
            
    def check_connection(self) -> bool:
        """Check if MT5 connection is still active"""
        current_time = time.time()
        if current_time - self.last_connection_check < self.connection_check_interval:
            return self.connected
            
        self.last_connection_check = current_time
        
        if not mt5.terminal_info():
            self.logger.warning("MT5 connection lost")
            self.connected = False
            return False
            
        self.connected = True
        return True
    
    def calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        
        # Handle division by zero
        rs = pd.Series(np.where(avg_loss == 0, 100, avg_gain / avg_loss), index=avg_loss.index)
        return 100 - (100 / (1 + rs))
    
    def calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average Directional Index"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        # True Range
        tr1 = abs(high - low)
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        
        # Plus Directional Movement (+DM)
        plus_dm = high.diff()
        plus_dm = pd.Series(np.where((plus_dm > 0) & (plus_dm > abs(low.diff())), plus_dm, 0), index=plus_dm.index)
        
        # Minus Directional Movement (-DM)
        minus_dm = low.shift(1) - low
        minus_dm = pd.Series(np.where((minus_dm > 0) & (minus_dm > abs(high.diff())), minus_dm, 0), index=minus_dm.index)
        
        # Smoothed +DM and -DM
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        
        # Directional Movement Index (DX)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        
        # Average Directional Index (ADX)
        adx = dx.rolling(period).mean()
        
        return adx
    
    def calculate_bollinger_bands(self, df: pd.DataFrame, period: int = 20, std_dev: float = 2) -> Dict[str, pd.Series]:
        """Calculate Bollinger Bands"""
        middle = df['close'].rolling(period).mean()
        std = df['close'].rolling(period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return {
            'middle': middle,
            'upper': upper,
            'lower': lower
        }
    
    def calculate_obv(self, df: pd.DataFrame) -> pd.Series:
        """Calculate On-Balance Volume"""
        obv = pd.Series(0, index=df.index)
        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + df['tick_volume'].iloc[i]
            elif df['close'].iloc[i] < df['close'].iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - df['tick_volume'].iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        
        return obv
    
    def get_market_data(self, symbol: str, timeframe: int, bars: int = 300) -> Dict[str, Any]:
        """Get market data including calculated indicators"""
        if not self.check_connection():
            return {
                "success": False,
                "data": {},
                "analysis": {},
                "message": "Not connected to MT5"
            }
            
        # Convert timeframe minutes to MT5 timeframe constant
        tf_map = {1: mt5.TIMEFRAME_M1, 5: mt5.TIMEFRAME_M5, 15: mt5.TIMEFRAME_M15, 
                 30: mt5.TIMEFRAME_M30, 60: mt5.TIMEFRAME_H1, 240: mt5.TIMEFRAME_H4,
                 1440: mt5.TIMEFRAME_D1}
        mt5_timeframe = tf_map.get(timeframe, mt5.TIMEFRAME_M15)
        
        # Get rates
        rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, bars)
        if rates is None or len(rates) < 200:  # Need at least 200 bars for EMA 200
            error = mt5.last_error()
            self.logger.error(f"Failed to retrieve market data: {error}")
            return {
                "success": False,
                "data": {},
                "analysis": {},
                "message": f"Failed to retrieve enough market data: {error}"
            }
            
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # Calculate EMAs
        for period in [5, 8, 13, 21, 50, 200]:
            df[f'EMA_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        # Calculate RSI
        df['RSI'] = self.calculate_rsi(df)
        
        # Calculate ADX
        df['ADX'] = self.calculate_adx(df)
        
        # Calculate Bollinger Bands
        bb = self.calculate_bollinger_bands(df)
        df['BB_Middle'] = bb['middle']
        df['BB_Upper'] = bb['upper']
        df['BB_Lower'] = bb['lower']
        
        # Calculate OBV and its EMA
        df['OBV'] = self.calculate_obv(df)
        df['OBV_EMA_20'] = df['OBV'].ewm(span=20, adjust=False).mean()
        
        # Get latest values from the last completed candle
        latest_idx = len(df) - 2  # Last closed candle
        
        try:
            latest_data = {
                "time": df['time'].iloc[latest_idx].strftime("%Y-%m-%d %H:%M:%S"),
                "open": float(df['open'].iloc[latest_idx]),
                "high": float(df['high'].iloc[latest_idx]),
                "low": float(df['low'].iloc[latest_idx]),
                "close": float(df['close'].iloc[latest_idx]),
                "volume": float(df['tick_volume'].iloc[latest_idx]),
                "ema_5": float(df['EMA_5'].iloc[latest_idx]),
                "ema_8": float(df['EMA_8'].iloc[latest_idx]),
                "ema_13": float(df['EMA_13'].iloc[latest_idx]),
                "ema_21": float(df['EMA_21'].iloc[latest_idx]),
                "ema_50": float(df['EMA_50'].iloc[latest_idx]),
                "ema_200": float(df['EMA_200'].iloc[latest_idx]),
                "rsi": float(df['RSI'].iloc[latest_idx]),
                "adx": float(df['ADX'].iloc[latest_idx]),
                "bb_upper": float(df['BB_Upper'].iloc[latest_idx]),
                "bb_middle": float(df['BB_Middle'].iloc[latest_idx]),
                "bb_lower": float(df['BB_Lower'].iloc[latest_idx]),
                "obv": float(df['OBV'].iloc[latest_idx]),
                "obv_ema_20": float(df['OBV_EMA_20'].iloc[latest_idx])
            }
        except (IndexError, KeyError) as e:
            self.logger.error(f"Error extracting indicator values: {str(e)}")
            return {
                "success": False,
                "data": {},
                "analysis": {},
                "message": f"Error extracting indicator values: {str(e)}"
            }
        
        # Analyze market conditions with comprehensive strategies
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return {
                "success": False,
                "data": {},
                "analysis": {},
                "message": f"Failed to get symbol info for {symbol}"
            }
            
        point = symbol_info.point
        pip_multiplier = 0.1 / point if symbol.startswith("XAU") else 1.0
        
        # Basic trend analysis
        ema_5 = latest_data["ema_5"]
        ema_8 = latest_data["ema_8"]
        ema_13 = latest_data["ema_13"]
        ema_21 = latest_data["ema_21"]
        ema_50 = latest_data["ema_50"]
        ema_200 = latest_data["ema_200"]
        current_close = latest_data["close"]
        current_rsi = latest_data["rsi"]
        current_adx = latest_data["adx"]
        bb_upper = latest_data["bb_upper"]
        bb_lower = latest_data["bb_lower"]
        current_obv = latest_data["obv"]
        current_obv_ema20 = latest_data["obv_ema_20"]
        
        # Determine long-term trend
        long_term_trend = "BULLISH" if ema_50 > ema_200 else "BEARISH"
        
        # Determine short-term trend
        if ema_5 > ema_8 > ema_13:
            short_term_trend = "BULLISH"
        elif ema_13 > ema_8 > ema_5:
            short_term_trend = "BEARISH"
        else:
            short_term_trend = "NEUTRAL"
            
        # Check if EMA 50 and 200 are close to crossing (potential golden/death cross)
        ema_distance_pips = abs(ema_50 - ema_200) / (point * pip_multiplier)
        potential_crossover = ema_distance_pips < 25  # Within 25 pips
        
        # Check for market choppiness (EMAs close together)
        ema_distances = [
            abs(ema_5 - ema_8) / (point * pip_multiplier),
            abs(ema_8 - ema_13) / (point * pip_multiplier),
            abs(ema_5 - ema_13) / (point * pip_multiplier)
        ]
        max_distance = max(ema_distances)
        is_choppy = max_distance <= 10  # Within 10 pips
        
        # Strategy 1: EMA Cross Strategy
        ema_cross_buy = (
            ema_5 > ema_8 > ema_13 and
            long_term_trend == "BULLISH"
        )
        
        ema_cross_sell = (
            ema_13 > ema_8 > ema_5 and
            long_term_trend == "BEARISH"
        )
        
        # Strategy 2: Bollinger Band Bounce Strategy
        bb_bounce_buy = (
            current_close <= bb_lower and
            long_term_trend == "BULLISH" and
            not is_choppy
        )
        
        bb_bounce_sell = (
            current_close >= bb_upper and
            long_term_trend == "BEARISH" and
            not is_choppy
        )
        
        # Strategy 3: Trend Following with EMA 50/200
        trend_following_buy = (
            ema_50 > ema_200 and
            current_close > ema_50 and
            short_term_trend == "BULLISH"
        )
        
        trend_following_sell = (
            ema_200 > ema_50 and
            current_close < ema_50 and
            short_term_trend == "BEARISH"
        )
        
        # Strategy 4: RSI + ADX Strategy
        rsi_adx_buy = (
            current_rsi < 30 and
            current_adx > 25 and
            long_term_trend == "BULLISH"
        )
        
        rsi_adx_sell = (
            current_rsi > 70 and
            current_adx > 25 and
            long_term_trend == "BEARISH"
        )
        
        # Strategy 5: OBV Confirmation Strategy
        obv_buy = (
            current_obv > current_obv_ema20 and
            short_term_trend == "BULLISH"
        )
        
        obv_sell = (
            current_obv < current_obv_ema20 and
            short_term_trend == "BEARISH"
        )
        
        # Strategy 6: Comprehensive Strategy (combination of multiple indicators)
        comprehensive_buy = (
            ema_50 > ema_200 and
            ema_5 > ema_8 > ema_13 and
            current_rsi < 40 and
            current_adx > 20 and
            current_close <= bb_lower * 1.005 and
            current_obv > current_obv_ema20
        )
        
        comprehensive_sell = (
            ema_200 > ema_50 and
            ema_13 > ema_8 > ema_5 and
            current_rsi > 60 and
            current_adx > 20 and
            current_close >= bb_upper * 0.995 and
            current_obv < current_obv_ema20
        )
        
        # Count buy and sell signals
        buy_signals = sum([
            ema_cross_buy,
            bb_bounce_buy,
            trend_following_buy,
            rsi_adx_buy,
            obv_buy,
            comprehensive_buy
        ])
        
        sell_signals = sum([
            ema_cross_sell,
            bb_bounce_sell,
            trend_following_sell,
            rsi_adx_sell,
            obv_sell,
            comprehensive_sell
        ])
        
        # Determine overall market state and signals
        market_state = "OCCASIONAL"
        if is_choppy or potential_crossover:
            market_state = "OCCASIONAL"
        elif buy_signals > sell_signals and buy_signals >= 3:
            market_state = "BULLISH"
        elif sell_signals > buy_signals and sell_signals >= 3:
            market_state = "BEARISH"
        else:
            market_state = long_term_trend if not is_choppy else "OCCASIONAL"
        
        # Compile analysis results
        analysis = {
            "long_term_trend": long_term_trend,
            "short_term_trend": short_term_trend,
            "ema_50_200_distance_pips": float(ema_distance_pips),
            "potential_crossover": potential_crossover,
            "is_choppy": is_choppy,
            "market_state": market_state,
            "buy_signals": int(buy_signals),
            "sell_signals": int(sell_signals),
            "strategies": {
                "ema_cross_buy": bool(ema_cross_buy),
                "ema_cross_sell": bool(ema_cross_sell),
                "bb_bounce_buy": bool(bb_bounce_buy),
                "bb_bounce_sell": bool(bb_bounce_sell),
                "trend_following_buy": bool(trend_following_buy),
                "trend_following_sell": bool(trend_following_sell),
                "rsi_adx_buy": bool(rsi_adx_buy),
                "rsi_adx_sell": bool(rsi_adx_sell),
                "obv_buy": bool(obv_buy),
                "obv_sell": bool(obv_sell),
                "comprehensive_buy": bool(comprehensive_buy),
                "comprehensive_sell": bool(comprehensive_sell)
            },
            "strong_buy": buy_signals >= 3 and market_state == "BULLISH",
            "strong_sell": sell_signals >= 3 and market_state == "BEARISH"
        }
        
        self.logger.info(f"Market analysis for {symbol}: {analysis['market_state']} (Buy: {buy_signals}, Sell: {sell_signals})")
        
        return {
            "success": True,
            "data": latest_data,
            "analysis": analysis,
            "message": "Market data retrieved successfully"
        }
    
    def check_open_positions_count(self, symbol: str) -> int:
        """Check how many positions are currently open for a symbol"""
        if not self.check_connection():
            self.logger.warning("Cannot check positions count: Not connected to MT5")
            return 0
        
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            error_code = mt5.last_error()
            if error_code == 0:  # No positions
                return 0
            
            self.logger.error(f"Failed to get positions count, error code: {error_code}")
            return 0
        
        return len(positions)

    def place_order(self, symbol: str, order_type: str, volume: float, 
                    use_tp_sl: bool = True, tp_pips: Optional[float] = 30, 
                    sl_pips: Optional[float] = 20) -> Dict[str, Any]:
        """Place a market order with position limit check"""
        if not self.check_connection():
            return {"success": False, "order_id": None, "message": "Not connected to MT5"}

        # Check position limit - don't allow more than 4 open positions
        open_positions_count = self.check_open_positions_count(symbol)
        if open_positions_count >= 4:
            return {
                "success": False, 
                "order_id": None, 
                "message": f"Position limit reached: {open_positions_count}/4 positions already open"
            }

        # Get symbol info
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return {"success": False, "order_id": None, "message": f"Failed to get symbol info for {symbol}"}

        # Map order type
        mt5_order_type = mt5.ORDER_TYPE_BUY if order_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL

        # Retry loop for requotes
        for attempt in range(3):
            # Get latest tick data
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                return {"success": False, "order_id": None, "message": f"Failed to get tick data for {symbol}"}

            price = tick.ask if mt5_order_type == mt5.ORDER_TYPE_BUY else tick.bid
            digits = symbol_info.digits

            # Calculate TP/SL
            tp_price = None
            sl_price = None
            if use_tp_sl and tp_pips and sl_pips:
                point = symbol_info.point
                pip_multiplier = 0.1 / point if symbol.startswith("XAU") else 1.0
                tp_distance = tp_pips * pip_multiplier * point
                sl_distance = sl_pips * pip_multiplier * point

                if mt5_order_type == mt5.ORDER_TYPE_BUY:
                    tp_price = round(price + tp_distance, digits)
                    sl_price = round(price - sl_distance, digits)
                else:
                    tp_price = round(price - tp_distance, digits)
                    sl_price = round(price + sl_distance, digits)

            # Prepare order request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": volume,
                "type": mt5_order_type,
                "price": price,
                "deviation": 10,
                "magic": 234000,
                "comment": f"{'BUY' if mt5_order_type == mt5.ORDER_TYPE_BUY else 'SELL'} by MT5Agent",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            if use_tp_sl and tp_price and sl_price:
                request["tp"] = tp_price
                request["sl"] = sl_price

            # Send order
            self.logger.info(f"Sending order: {request}")
            result = mt5.order_send(request)

            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                self.logger.info(f"Order placed successfully, ticket: {result.order}")
                return {"success": True, "order_id": result.order, "message": f"Order placed at {price}"}
            elif result and result.retcode == mt5.TRADE_RETCODE_REQUOTE:
                self.logger.warning(f"Requote error, attempt {attempt+1}/3")
                if attempt < 2:
                    time.sleep(1)  # Wait before retrying
            else:
                error_msg = f"Failed to place order, attempt {attempt+1}/3, error code: {result.retcode if result else 'No result'}"
                self.logger.warning(error_msg)
                if attempt < 2:
                    time.sleep(1)

        return {"success": False, "order_id": None, "message": "Failed to place order after 3 attempts"}
    
    def close_positions(self, symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
        """Close positions for a symbol with optional type filter"""
        if not self.check_connection():
            return {
                "success": False,
                "closed_count": 0,
                "message": "Not connected to MT5"
            }
            
        # Get positions
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            error_code = mt5.last_error()
            if error_code == 0:  # No positions
                return {
                    "success": True,
                    "closed_count": 0,
                    "message": f"No positions found for {symbol}"
                }
                
            self.logger.error(f"Failed to get positions, error code: {error_code}")
            return {
                "success": False,
                "closed_count": 0,
                "message": f"Failed to get positions, error code: {error_code}"
            }
        
        # Filter by type if specified
        if position_type:
            mt5_position_type = mt5.ORDER_TYPE_BUY if position_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
            positions = [pos for pos in positions if pos.type == mt5_position_type]
            
        if not positions:
            return {
                "success": True,
                "closed_count": 0,
                "message": f"No matching positions found for {symbol}"
            }
            
        # Close positions
        closed_count = 0
        failed_count = 0
        
        for position in positions:
            # Determine correct price and order type for closing
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                self.logger.error("No tick data; cannot close position")
                failed_count += 1
                continue
    
            if position.type == mt5.ORDER_TYPE_BUY:
                close_type = mt5.ORDER_TYPE_SELL
                price = tick.bid
            else:
                close_type = mt5.ORDER_TYPE_BUY
                price = tick.ask
    
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "position": position.ticket,
                "volume": position.volume,
                "type": close_type,
                "price": price,
                "deviation": 10,
                "magic": 234000,
                "comment": "Close by MT5Agent",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Try up to 3 times
            for attempt in range(3):
                result = mt5.order_send(request)
                
                if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                    self.logger.info(f"Successfully closed position #{position.ticket}")
                    closed_count += 1
                    break
                    
                # If position already closed
                if result and result.retcode == mt5.TRADE_RETCODE_INVALID_ORDER:
                    self.logger.warning(f"Position #{position.ticket} already closed or doesn't exist")
                    closed_count += 1
                    break
                    
                self.logger.warning(f"Failed to close position #{position.ticket}, error code: {result.retcode if result else 'No result'}, attempt {attempt+1}/3")
                if attempt < 2:
                    time.sleep(1)
            else:
                failed_count += 1
                
        return {
            "success": failed_count == 0,
            "closed_count": closed_count,
            "message": f"Closed {closed_count} positions, failed to close {failed_count} positions"
        }
    
    def get_positions(self, symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
        """Get open positions for a symbol with optional type filter"""
        if not self.check_connection():
            return {
                "success": False,
                "positions": [],
                "message": "Not connected to MT5"
            }
            
        # Get positions
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            error_code = mt5.last_error()
            if error_code == 0:  # No positions
                return {
                    "success": True,
                    "positions": [],
                    "message": f"No positions found for {symbol}"
                }
                
            self.logger.error(f"Failed to get positions, error code: {error_code}")
            return {
                "success": False,
                "positions": [],
                "message": f"Failed to get positions, error code: {error_code}"
            }
        
        # Filter by type if specified
        if position_type:
            mt5_position_type = mt5.ORDER_TYPE_BUY if position_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
            positions = [pos for pos in positions if pos.type == mt5_position_type]
            
        # Format positions for output
        formatted_positions = []
        for pos in positions:
            position_type = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            formatted_positions.append({
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": position_type,
                "volume": pos.volume,
                "open_price": pos.price_open,
                "current_price": pos.price_current,
                "profit": pos.profit,
                "swap": pos.swap,
                "open_time": datetime.fromtimestamp(pos.time).strftime("%Y-%m-%d %H:%M:%S")
            })
            
        return {
            "success": True,
            "positions": formatted_positions,
            "message": f"Found {len(formatted_positions)} positions for {symbol}"
        }


# Create MT5 handler instance
mt5_handler = MT5Handler()

# Define tools using the handler
def connect_mt5(login: int, password: str, server: str) -> Dict[str, Any]:
    """Connect to MT5 trading terminal with specified credentials"""
    return mt5_handler.connect(login, password, server)

def get_market_data(symbol: str, timeframe: int, bars: int = 300) -> Dict[str, Any]:
    """Get market data with indicators and analysis"""
    return mt5_handler.get_market_data(symbol, timeframe, bars)

def place_order(symbol: str, order_type: str, volume: float, 
                use_tp_sl: bool = True, tp_pips: Optional[float] = 30, 
                sl_pips: Optional[float] = 20) -> Dict[str, Any]:
    """Place a market order with optional TP/SL"""
    return mt5_handler.place_order(symbol, order_type, volume, use_tp_sl, tp_pips, sl_pips)

def close_positions(symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
    """Close positions for a symbol with optional type filter"""
    return mt5_handler.close_positions(symbol, position_type)

def get_positions(symbol: str, position_type: Optional[str] = None) -> Dict[str, Any]:
    """Get open positions for a symbol with optional type filter"""
    return mt5_handler.get_positions(symbol, position_type)


# Create LangChain tools
connect_mt5_tool = StructuredTool.from_function(
    func=connect_mt5,
    name="connect_mt5",
    description="Connect to the MetaTrader 5 terminal with login credentials",
    args_schema=MT5ConnectionInput,
    return_direct=False
)

get_market_data_tool = StructuredTool.from_function(
    func=get_market_data,
    name="get_market_data",
    description="Get market data with analysis for a symbol at specified timeframe",
    args_schema=MarketDataInput,
    return_direct=False
)

place_order_tool = StructuredTool.from_function(
    func=place_order,
    name="place_order",
    description="Place a buy or sell market order with optional take profit and stop loss",
    args_schema=TradeOrderInput,
    return_direct=False
)

close_positions_tool = StructuredTool.from_function(
    func=close_positions,
    name="close_positions",
    description="Close open positions for a symbol with optional type filter",
    args_schema=ClosePositionsInput,
    return_direct=False
)

get_positions_tool = StructuredTool.from_function(
    func=get_positions,
    name="get_positions",
    description="Get open positions for a symbol with optional type filter",
    args_schema=GetPositionsInput,
    return_direct=False
)

# Combine all tools into a list for convenience
mt5_tools = [
    connect_mt5_tool,
    get_market_data_tool,
    place_order_tool,
    close_positions_tool,
    get_positions_tool
]
