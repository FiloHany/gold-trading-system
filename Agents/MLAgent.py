import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import datetime
import time
import logging
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List, Union, Optional
from pydantic import BaseModel, Field
from collections import deque

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"ml_trading_agent_{datetime.date.today().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MLTradingAgent:
    def __init__(self, 
                 symbol="XAUUSD", 
                 timeframes=None, 
                 lot_size=0.01, 
                 sl_percent=0.7, 
                 tp_percent=1.5,
                 model_path=None,
                 login=None,
                 password=None,
                 server=None):
        """
        Initialize the ML Trading Agent that combines ML predictions with risk management
        
        Parameters:
        -----------
        symbol : str
            Trading symbol (default: XAUUSD)
        timeframes : dict
            Dictionary of timeframes with their corresponding MT5 constants
        lot_size : float
            Size of each trade lot
        sl_percent : float
            Stop loss percentage
        tp_percent : float
            Take profit percentage
        model_path : str
            Path to saved model (if None, a new model will be trained)
        login : int
            MT5 account login
        password : str
            MT5 account password
        server : str
            MT5 server name
        """
        # Trading parameters
        self.symbol = symbol
        self.timeframes = timeframes or {
            '3min': mt5.TIMEFRAME_M3,
            '5min': mt5.TIMEFRAME_M5,
            '15min': mt5.TIMEFRAME_M15
        }
        self.lot_size = lot_size
        self.sl_percent = sl_percent
        self.tp_percent = tp_percent
        
        # ML model parameters
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        # MT5 connection parameters
        self.login = login
        self.password = password
        self.server = server
        self.connected = False
        
        # State tracking
        self.market_state = "UNKNOWN"
        self.last_prediction_time = None
        self.last_analysis_time = None
        self.last_action_time = None
        self.prediction_cooldown = 180  # seconds
        self.recent_trades = deque(maxlen=10)
        self.trade_count = 0
        self.consecutive_losses = 0
        self.active_strategy = "NONE"
        
        # For risk management
        self.max_trades_per_day = 5
        self.trades_today = 0
        self.last_day_checked = datetime.datetime.now().day
        self.max_open_positions = 4
        
        # For feature engineering
        self.lookback_periods = {
            '3min': 50,
            '5min': 30,
            '15min': 20
        }
        
    def initialize_mt5(self):
        """
        Initialize and authenticate the connection with MetaTrader 5
        """
        if not mt5.initialize():
            logger.error(f"Failed to initialize MT5: {mt5.last_error()}")
            return False
        
        # Check if the symbol exists
        if not mt5.symbol_select(self.symbol, True):
            logger.error(f"Failed to select {self.symbol}: {mt5.last_error()}")
            mt5.shutdown()
            return False
            
        logger.info(f"MT5 initialized successfully. Version: {mt5.version()}")
        return True
    
    def authenticate(self):
        """
        Authenticate with the MetaTrader 5 account
        """
        if not self.login or not self.password or not self.server:
            logger.error("Login credentials not provided")
            return False
            
        if not mt5.login(self.login, self.password, self.server):
            logger.error(f"Failed to login: {mt5.last_error()}")
            mt5.shutdown()
            return False
        
        account_info = mt5.account_info()
        if account_info is None:
            logger.error("Failed to get account info")
            return False
            
        logger.info(f"Logged in as {account_info.name}, balance: {account_info.balance}")
        self.connected = True
        return True
        
    def fetch_data(self, timeframe_name, timeframe, num_bars=1000):
        """
        Fetch OHLC data for the given timeframe
        
        Parameters:
        -----------
        timeframe_name : str
            Name of the timeframe
        timeframe : int
            MT5 timeframe constant
        num_bars : int
            Number of bars to fetch
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with OHLC data
        """
        # Fetch historical data
        rates = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, num_bars)
        
        if rates is None or len(rates) == 0:
            logger.error(f"Failed to get {timeframe_name} data: {mt5.last_error()}")
            return None
            
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        
        # Convert time to datetime
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # Set time as index
        df.set_index('time', inplace=True)
        
        logger.info(f"Fetched {len(df)} {timeframe_name} candles for {self.symbol}")
        return df
    
    def engineer_features(self, df):
        """
        Extract price action features from OHLC data
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with OHLC data
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with engineered features
        """
        # Create a copy to avoid modifying the original
        df_features = df.copy()
        
        # Basic candle features
        df_features['body_size'] = abs(df['close'] - df['open'])
        df_features['candle_range'] = df['high'] - df['low']
        df_features['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df_features['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Candle type (bullish/bearish)
        df_features['is_bullish'] = (df['close'] > df['open']).astype(int)
        
        # Body to range ratio
        df_features['body_to_range'] = df_features['body_size'] / df_features['candle_range'].replace(0, np.nan).fillna(1)
        
        # Previous candle comparison
        df_features['prev_body_size'] = df_features['body_size'].shift(1)
        df_features['prev_candle_range'] = df_features['candle_range'].shift(1)
        df_features['prev_close'] = df['close'].shift(1)
        df_features['price_change'] = df['close'] - df_features['prev_close']
        df_features['price_change_pct'] = df_features['price_change'] / df_features['prev_close'] * 100
        
        # Price action patterns
        # Engulfing pattern
        df_features['bullish_engulfing'] = ((df['open'] < df['close'].shift(1)) & 
                                           (df['close'] > df['open'].shift(1)) & 
                                           (df['close'] > df['open'])).astype(int)
        
        df_features['bearish_engulfing'] = ((df['open'] > df['close'].shift(1)) & 
                                           (df['close'] < df['open'].shift(1)) & 
                                           (df['close'] < df['open'])).astype(int)
        
        # Add EMA indicators
        for window in [5, 8, 13, 50, 200]:
            df_features[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()
        
        # Momentum indicators based on price action
        df_features['close_to_high'] = (df['high'] - df['close']) / df_features['candle_range'].replace(0, np.nan).fillna(1)
        df_features['close_to_low'] = (df['close'] - df['low']) / df_features['candle_range'].replace(0, np.nan).fillna(1)
        
        # Volatility based on price action
        df_features['volatility'] = df_features['candle_range'].rolling(window=5).std()
        
        # Relative position within recent range
        for window in [10, 20]:
            high_max = df['high'].rolling(window=window).max()
            low_min = df['low'].rolling(window=window).min()
            range_diff = high_max - low_min
            df_features[f'rel_position_{window}'] = (df['close'] - low_min) / range_diff.replace(0, np.nan).fillna(1)
        
        # Higher timeframe context
        df_features['higher_tf_momentum'] = df['close'].diff(5).rolling(window=3).mean()
        
        # Check for choppy market (range-bound conditions)
        df_features['is_choppy'] = (abs(df_features['ema_5'] - df_features['ema_50']) / df_features['ema_50'] < 0.001).astype(int)
        
        # Trend direction features
        df_features['long_term_trend'] = ((df_features['ema_50'] > df_features['ema_200']) & 
                                         (df_features['ema_5'] > df_features['ema_50'])).astype(int)
        df_features['short_term_trend'] = ((df_features['ema_5'] > df_features['ema_8']) & 
                                          (df_features['ema_8'] > df_features['ema_13'])).astype(int)
        
        # Potential crossover detection
        df_features['potential_crossover'] = (abs(df_features['ema_5'] - df_features['ema_8']) / 
                                           df_features['ema_8'] < 0.0005).astype(int)
        
        # Handle NaN values
        df_features = df_features.fillna(0)
        
        return df_features
    
    def create_target_variable(self, df, forward_periods=3):
        """
        Create target variable for machine learning based on future price movement
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with OHLC data
        forward_periods : int
            Number of periods to look forward for price prediction
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with target variable
        """
        # Future price change
        df['future_price'] = df['close'].shift(-forward_periods)
        df['future_change'] = (df['future_price'] - df['close']) / df['close'] * 100
        
        # Classification target: 1 for up movement, 0 for down movement
        df['target'] = (df['future_change'] > 0).astype(int)
        
        # Handle NaN values
        df.dropna(inplace=True)
        
        return df
    
    def prepare_training_data(self):
        """
        Prepare data for training the machine learning model
        
        Returns:
        --------
        dict
            Dictionary containing X_train, y_train, scaler, feature_columns
        """
        features_per_timeframe = {}
        
        # Fetch and process data for each timeframe
        for tf_name, tf_const in self.timeframes.items():
            # Fetch more historical data for training
            df = self.fetch_data(tf_name, tf_const, num_bars=2000)
            if df is None:
                continue
                
            # Engineer features
            df_features = self.engineer_features(df)
            
            # Create target variable
            if tf_name == '3min':  # Only create target for main timeframe
                df_features = self.create_target_variable(df_features)
                target = df_features['target']
            
            # Store features
            features_per_timeframe[tf_name] = df_features
        
        if '3min' not in features_per_timeframe:
            logger.error("Failed to prepare training data: 3min timeframe data missing")
            return None
        
        # Combine features from all timeframes
        main_df = features_per_timeframe['3min']
        X = main_df.drop(['open', 'high', 'low', 'close', 'tick_volume', 
                         'spread', 'real_volume', 'target', 'future_price', 
                         'future_change'], axis=1, errors='ignore')
        
        # Resample higher timeframe data to match 3min
        for tf_name, df in features_per_timeframe.items():
            if tf_name != '3min':
                # Select only relevant feature columns
                feature_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 
                                                                        'tick_volume', 'spread', 'real_volume']]
                
                # Resample to 3min frequency and forward fill
                df_resampled = df[feature_cols].resample('3min').ffill()
                
                # Merge with main dataframe
                X = X.join(df_resampled, rsuffix=f'_{tf_name}')
        
        # Handle NaN values
        X = X.fillna(0)
        
        # Align with target
        X = X.loc[target.index]
        y = target
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        return {
            'X_train': X_scaled,
            'y_train': y,
            'feature_columns': X.columns,
            'scaler': scaler
        }
    
    def train_model(self, X_train, y_train):
        """
        Train a machine learning model using the prepared data
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Scaled feature matrix
        y_train : pandas.Series
            Target variable
            
        Returns:
        --------
        RandomForestClassifier
            Trained model
        """
        # Initialize model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        
        # Train model
        model.fit(X_train, y_train)
        
        # Log training results
        accuracy = model.score(X_train, y_train)
        logger.info(f"Model trained with in-sample accuracy: {accuracy:.4f}")
        
        return model
    
    def save_model(self, model, scaler, feature_columns):
        """
        Save the trained model and scaler to disk
        
        Parameters:
        -----------
        model : RandomForestClassifier
            Trained model
        scaler : StandardScaler
            Fitted scaler
        feature_columns : list
            List of feature column names
        """
        if not os.path.exists('models'):
            os.makedirs('models')
            
        joblib.dump(model, 'models/ml_trading_model.pkl')
        joblib.dump(scaler, 'models/ml_trading_scaler.pkl')
        pd.Series(feature_columns).to_csv('models/feature_columns.csv', index=False)
        
        logger.info("Model and scaler saved to disk")
    
    def load_model(self):
        """
        Load the trained model and scaler from disk
        
        Returns:
        --------
        tuple
            (model, scaler, feature_columns)
        """
        try:
            model = joblib.load('models/ml_trading_model.pkl')
            scaler = joblib.load('models/ml_trading_scaler.pkl')
            feature_columns = pd.read_csv('models/feature_columns.csv').iloc[:, 0].tolist()
            
            logger.info("Model and scaler loaded from disk")
            return model, scaler, feature_columns
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return None, None, None
    
    def prepare_prediction_data(self):
        """
        Prepare data for making predictions
        
        Returns:
        --------
        tuple
            (X, feature_columns) or (None, None) if data preparation fails
        """
        features_per_timeframe = {}
        
        # Fetch and process data for each timeframe
        for tf_name, tf_const in self.timeframes.items():
            # Use lookback_periods to determine how many bars to fetch
            num_bars = self.lookback_periods.get(tf_name, 50)
            df = self.fetch_data(tf_name, tf_const, num_bars=num_bars)
            if df is None:
                continue
                
            # Engineer features
            df_features = self.engineer_features(df)
            
            # Store features
            features_per_timeframe[tf_name] = df_features
        
        if '3min' not in features_per_timeframe:
            logger.error("Failed to prepare prediction data: 3min timeframe data missing")
            return None, None
        
        # Get current market data for state determination
        main_df = features_per_timeframe['3min']
        current_data = main_df.iloc[-1]
        
        # Determine market state based on indicators
        long_term_trend = "BULLISH" if current_data["ema_50"] > current_data["ema_200"] else "BEARISH"
        short_term_trend = "BULLISH" if current_data["ema_5"] > current_data["ema_8"] > current_data["ema_13"] else (
            "BEARISH" if current_data["ema_13"] > current_data["ema_8"] > current_data["ema_5"] else "NEUTRAL"
        )
        
        is_choppy = current_data["is_choppy"] == 1
        
        # Set market state
        if is_choppy:
            self.market_state = "OCCASIONAL"
        elif long_term_trend == short_term_trend:
            self.market_state = long_term_trend
        else:
            self.market_state = "TRANSITION"
        
        # Store current market data analysis
        self.current_market_data = {
            'close': current_data['close'],
            'ema_5': current_data['ema_5'],
            'ema_8': current_data['ema_8'],
            'ema_13': current_data['ema_13'],
            'ema_50': current_data['ema_50'],
            'ema_200': current_data['ema_200'],
            'is_choppy': is_choppy,
            'long_term_trend': long_term_trend,
            'short_term_trend': short_term_trend,
            'market_state': self.market_state
        }
        
        # Prepare features for ML prediction
        X = main_df.drop(['open', 'high', 'low', 'close', 'tick_volume', 
                         'spread', 'real_volume'], axis=1, errors='ignore')
        
        # Resample higher timeframe data to match 3min
        for tf_name, df in features_per_timeframe.items():
            if tf_name != '3min':
                # Select only relevant feature columns
                feature_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 
                                                                        'tick_volume', 'spread', 'real_volume']]
                
                # Resample to 3min frequency and forward fill
                df_resampled = df[feature_cols].resample('3min').ffill()
                
                # Merge with main dataframe
                X = X.join(df_resampled, rsuffix=f'_{tf_name}')
        
        # Handle NaN values
        X = X.fillna(0)
        
        return X.iloc[-1:], X.columns.tolist()
    
    def predict(self):
        """
        Make ML predictions based on current market data
        
        Returns:
        --------
        tuple
            (prediction, probability) where prediction is 1 for buy, 0 for no action, -1 for sell
        """
        # Check if model is loaded
        if self.model is None or self.scaler is None:
            logger.error("Model or scaler not loaded")
            return 0, 0
            
        # Prepare prediction data
        X, features = self.prepare_prediction_data()
        if X is None:
            logger.error("Failed to prepare prediction data")
            return 0, 0
        
        try:
            # Align features with the model's expected features
            missing_features = set(self.feature_columns) - set(features)
            for feature in missing_features:
                X[feature] = 0
                
            X = X[self.feature_columns]  # Reorder columns to match training data
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make prediction
            pred_proba = self.model.predict_proba(X_scaled)[0]
            
            # Use stronger confidence threshold for signals (65%)
            prediction = 1 if pred_proba[1] > 0.65 else (-1 if pred_proba[0] > 0.65 else 0)
            
            logger.info(f"ML Prediction: {prediction}, Buy probability: {pred_proba[1]:.4f}, Sell probability: {pred_proba[0]:.4f}")
            return prediction, pred_proba
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return 0, 0
    
    def evaluate_strategies(self):
        """
        Evaluate all trading strategies and return results
        
        Returns:
        --------
        dict
            Dictionary with strategy evaluation results
        """
        if not hasattr(self, 'current_market_data'):
            logger.error("No market data available for strategy evaluation")
            return {}
        
        market_data = self.current_market_data
        results = {}
        
        # Strategy 1: EMA Cross Strategy
        ema_cross_buy = (
            market_data["ema_5"] > market_data["ema_8"] > market_data["ema_13"] and
            market_data["long_term_trend"] == "BULLISH"
        )
        results["ema_cross_buy"] = ema_cross_buy
        
        ema_cross_sell = (
            market_data["ema_13"] > market_data["ema_8"] > market_data["ema_5"] and
            market_data["long_term_trend"] == "BEARISH"
        )
        results["ema_cross_sell"] = ema_cross_sell
        
        # Strategy 2: Bollinger Band Bounce (simulated using EMA values)
        bb_bounce_buy = (
            market_data["close"] < market_data["ema_50"] * 0.997 and  # Close below lower band
            market_data["long_term_trend"] == "BULLISH" and
            not market_data["is_choppy"]
        )
        results["bb_bounce_buy"] = bb_bounce_buy
        
        bb_bounce_sell = (
            market_data["close"] > market_data["ema_50"] * 1.003 and  # Close above upper band
            market_data["long_term_trend"] == "BEARISH" and
            not market_data["is_choppy"]
        )
        results["bb_bounce_sell"] = bb_bounce_sell
        
        # Strategy 3: Trend Following with EMA 50/200 
        trend_following_buy = (
            market_data["ema_50"] > market_data["ema_200"] and
            market_data["close"] > market_data["ema_50"] and
            market_data["short_term_trend"] == "BULLISH"
        )
        results["trend_following_buy"] = trend_following_buy
        
        trend_following_sell = (
            market_data["ema_200"] > market_data["ema_50"] and
            market_data["close"] < market_data["ema_50"] and
            market_data["short_term_trend"] == "BEARISH"
        )
        results["trend_following_sell"] = trend_following_sell
        
        # Aggregate signals
        buy_signals = sum([
            results["ema_cross_buy"],
            results["bb_bounce_buy"],
            results["trend_following_buy"]
        ])
        sell_signals = sum([
            results["ema_cross_sell"],
            results["bb_bounce_sell"],
            results["trend_following_sell"]
        ])
        
        results["strong_buy"] = buy_signals >= 2 and market_data["market_state"] == "BULLISH"
        results["strong_sell"] = sell_signals >= 2 and market_data["market_state"] == "BEARISH"
        
        logger.info(f"Strategy evaluation - Buy signals: {buy_signals}, Sell signals: {sell_signals}")
        logger.info(f"Strong Buy: {results['strong_buy']}, Strong Sell: {results['strong_sell']}")
        
        return results
    
    def calculate_sl_tp(self, prediction, current_price):
        """
        Calculate stop loss and take profit levels
        
        Parameters:
        -----------
        prediction : int
            Prediction (1 for buy, -1 for sell)
        current_price : float
            Current price
            
        Returns:
        --------
        tuple
            (stop_loss, take_profit) price levels
        """
        if prediction == 1:  # Buy
            stop_loss = current_price * (1 - self.sl_percent / 100)
            take_profit = current_price * (1 + self.tp_percent / 100)
        elif prediction == -1:  # Sell
            stop_loss = current_price * (1 + self.sl_percent / 100)
            take_profit = current_price * (1 - self.tp_percent / 100)
        else:
            stop_loss = take_profit = 0
            
        return stop_loss, take_profit
    
    def get_open_positions(self):
        """
        Get all open positions for the symbol
        
        Returns:
        --------
        list
            List of open positions
        """
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            logger.error(f"Failed to get positions: {mt5.last_error()}")
            return []
            
        position_list = []
        for position in positions:
            position_list.append({
                'ticket': position.ticket,
                'type': 'BUY' if position.type == mt5.POSITION_TYPE_BUY else 'SELL',
                'volume': position.volume,
                'open_price': position.price_open,
                'current_price': position.price_current,
                'profit': position.profit,
                'sl': position.sl,
                'tp': position.tp
            })
            
        return position_list
    
    def count_open_positions(self):
        """
        Count open positions for the symbol
        
        Returns:
        --------
        int
            Number of open positions
        """
        positions = self.get_open_positions()
        return len(positions)
    
    # Completion of the open_trade method
    def open_trade(self, prediction, probability):
        """
        Open a trade based on the prediction and probability
        
        Parameters:
        -----------
        prediction : int
            Prediction (1 for buy, -1 for sell)
        probability : list
            List with class probabilities [sell_prob, buy_prob]
            
        Returns:
        --------
        int
            Trade ticket number or 0 if no trade was opened
        """
        # Check daily trade limit
        current_day = datetime.datetime.now().day
        if current_day != self.last_day_checked:
            self.trades_today = 0
            self.last_day_checked = current_day
            
        if self.trades_today >= self.max_trades_per_day:
            logger.info(f"Daily trade limit reached ({self.max_trades_per_day})")
            return 0
        
        # Check if we have too many open positions
        open_positions = self.count_open_positions()
        if open_positions >= self.max_open_positions:
            logger.info(f"Max positions limit reached ({open_positions}/{self.max_open_positions})")
            return 0
        
        # Check if prediction is valid
        if prediction not in [1, -1]:
            logger.info("No trade signal")
            return 0
            
        # Check market state and ML confidence
        if prediction == 1:  # Buy signal
            if self.market_state != "BULLISH" or probability[1] < 0.65:
                logger.info(f"Buy signal not strong enough: Market={self.market_state}, Probability={probability[1]:.4f}")
                return 0
        elif prediction == -1:  # Sell signal
            if self.market_state != "BEARISH" or probability[0] < 0.65:
                logger.info(f"Sell signal not strong enough: Market={self.market_state}, Probability={probability[0]:.4f}")
                return 0
        
        # Get current price
        symbol_info = mt5.symbol_info_tick(self.symbol)
        if symbol_info is None:
            logger.error(f"Failed to get {self.symbol} info: {mt5.last_error()}")
            return 0
            
        current_price = symbol_info.ask if prediction == 1 else symbol_info.bid
        
        # Calculate stop loss and take profit
        stop_loss, take_profit = self.calculate_sl_tp(prediction, current_price)
        
        # Prepare trade request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_BUY if prediction == 1 else mt5.ORDER_TYPE_SELL,
            "price": current_price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": 10,
            "magic": 123456,
            "comment": "ML Trading Agent",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send trade request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to send order: {result.retcode}, {result.comment}")
            return 0
        
        # Update trade tracking
        self.trades_today += 1
        self.recent_trades.append({
            'ticket': result.order,
            'type': 'BUY' if prediction == 1 else 'SELL',
            'price': current_price,
            'timestamp': datetime.datetime.now(),
            'sl': stop_loss,
            'tp': take_profit
        })
        self.trade_count += 1
        self.last_action_time = datetime.datetime.now()
        
        logger.info(f"Trade opened: {'BUY' if prediction == 1 else 'SELL'}, Price: {current_price}, SL: {stop_loss}, TP: {take_profit}")
        return result.order
    
    def close_trade(self, ticket):
        """
        Close a specific trade by ticket
        
        Parameters:
        -----------
        ticket : int
            Trade ticket number
            
        Returns:
        --------
        bool
            True if closed successfully, False otherwise
        """
        # Get position info
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            logger.error(f"Position {ticket} not found: {mt5.last_error()}")
            return False
            
        position = position[0]
        
        # Prepare close request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if position.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY,
            "position": position.ticket,
            "price": mt5.symbol_info_tick(position.symbol).bid if position.type == mt5.POSITION_TYPE_BUY else mt5.symbol_info_tick(position.symbol).ask,
            "deviation": 10,
            "magic": 123456,
            "comment": "ML Trading Agent - Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send close request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to close position {ticket}: {result.comment}")
            return False
            
        logger.info(f"Position {ticket} closed successfully")
        return True
    
    def close_all_trades(self):
        """
        Close all open positions
        
        Returns:
        --------
        int
            Number of positions closed
        """
        positions = self.get_open_positions()
        closed_count = 0
        
        for position in positions:
            if self.close_trade(position['ticket']):
                closed_count += 1
                
        logger.info(f"Closed {closed_count} positions")
        return closed_count
    
    def update_stop_loss(self, ticket, new_sl):
        """
        Update stop loss for a position
        
        Parameters:
        -----------
        ticket : int
            Trade ticket number
        new_sl : float
            New stop loss price
            
        Returns:
        --------
        bool
            True if updated successfully, False otherwise
        """
        # Prepare modify request
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.symbol,
            "position": ticket,
            "sl": new_sl,
        }
        
        # Send modify request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to update SL for position {ticket}: {result.comment}")
            return False
            
        logger.info(f"SL updated for position {ticket} to {new_sl}")
        return True
    
    def adjust_trailing_stop(self):
        """
        Adjust trailing stops for all open positions
        
        Returns:
        --------
        int
            Number of positions adjusted
        """
        positions = self.get_open_positions()
        adjusted_count = 0
        
        for position in positions:
            # For buy positions
            if position['type'] == 'BUY':
                # Calculate new stop loss at x% below current price
                new_sl = position['current_price'] * (1 - self.sl_percent * 0.7 / 100)
                
                # Only move stop loss up, not down
                if new_sl > position['sl']:
                    if self.update_stop_loss(position['ticket'], new_sl):
                        adjusted_count += 1
            
            # For sell positions
            else:
                # Calculate new stop loss at x% above current price
                new_sl = position['current_price'] * (1 + self.sl_percent * 0.7 / 100)
                
                # Only move stop loss down, not up
                if new_sl < position['sl'] or position['sl'] == 0:
                    if self.update_stop_loss(position['ticket'], new_sl):
                        adjusted_count += 1
                        
        if adjusted_count > 0:
            logger.info(f"Adjusted trailing stops for {adjusted_count} positions")
        return adjusted_count
    
    def analyze_trading_performance(self):
        """
        Analyze recent trading performance
        
        Returns:
        --------
        dict
            Dictionary with performance metrics
        """
        positions = self.get_open_positions()
        total_profit = sum(p['profit'] for p in positions)
        
        # Calculate win rate from closed positions (if available)
        # This would require history data that we don't have in this implementation
        
        metrics = {
            'open_positions': len(positions),
            'total_open_profit': total_profit,
            'trades_today': self.trades_today,
            'trade_count': self.trade_count,
            'market_state': self.market_state
        }
        
        logger.info(f"Performance metrics: {metrics}")
        return metrics
    
    def run_trading_cycle(self):
        """
        Run a complete trading cycle:
        1. Prepare prediction data
        2. Make prediction
        3. Evaluate trading strategies
        4. Make trading decision
        5. Execute trade if conditions met
        6. Adjust trailing stops
        7. Analyze performance
        
        Returns:
        --------
        dict
            Dictionary with cycle results
        """
        now = datetime.datetime.now()
        
        # Check for prediction cooldown
        if self.last_prediction_time is not None:
            elapsed = (now - self.last_prediction_time).total_seconds()
            if elapsed < self.prediction_cooldown:
                logger.info(f"Prediction cooldown active, {self.prediction_cooldown - elapsed:.0f}s remaining")
                return {'status': 'cooldown'}
        
        # Load model if not already loaded
        if self.model is None:
            if self.model_path:
                self.model, self.scaler, self.feature_columns = self.load_model()
            else:
                # Train new model
                logger.info("Training new model...")
                training_data = self.prepare_training_data()
                if training_data:
                    self.model = self.train_model(training_data['X_train'], training_data['y_train'])
                    self.scaler = training_data['scaler']
                    self.feature_columns = training_data['feature_columns']
                    self.save_model(self.model, self.scaler, self.feature_columns)
        
        # Make prediction
        prediction, probability = self.predict()
        self.last_prediction_time = now
        
        # Evaluate strategies
        strategy_results = self.evaluate_strategies()
        
        # Make trading decision
        decision = "NO_ACTION"
        if prediction == 1 and strategy_results.get('strong_buy', False):
            decision = "BUY"
            # Open buy trade
            trade_ticket = self.open_trade(1, probability)
            if trade_ticket > 0:
                self.active_strategy = "ML_BUY"
        elif prediction == -1 and strategy_results.get('strong_sell', False):
            decision = "SELL"
            # Open sell trade
            trade_ticket = self.open_trade(-1, probability)
            if trade_ticket > 0:
                self.active_strategy = "ML_SELL"
        
        # Adjust trailing stops for existing positions
        adjusted = self.adjust_trailing_stop()
        
        # Analyze performance
        performance = self.analyze_trading_performance()
        
        # Update last analysis time
        self.last_analysis_time = now
        
        # Return cycle results
        results = {
            'status': 'completed',
            'prediction': prediction,
            'probability': probability.tolist() if hasattr(probability, 'tolist') else probability,
            'decision': decision,
            'market_state': self.market_state,
            'strategy_results': strategy_results,
            'positions_adjusted': adjusted,
            'performance': performance,
            'timestamp': now.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        logger.info(f"Trading cycle completed: {decision}")
        return results
    
    def start(self):
        """
        Start the trading agent
        """
        # Initialize MT5
        if not self.initialize_mt5():
            logger.error("Failed to initialize MT5, exiting")
            return
        
        # Authenticate if credentials provided
        if self.login:
            if not self.authenticate():
                logger.error("Failed to authenticate with MT5, exiting")
                return
        
        # Load or train model
        if self.model_path:
            self.model, self.scaler, self.feature_columns = self.load_model()
        else:
            # Train new model
            logger.info("Training new model...")
            training_data = self.prepare_training_data()
            if training_data:
                self.model = self.train_model(training_data['X_train'], training_data['y_train'])
                self.scaler = training_data['scaler']
                self.feature_columns = training_data['feature_columns']
                self.save_model(self.model, self.scaler, self.feature_columns)
        
        if self.model is None:
            logger.error("Failed to load or train model, exiting")
            return
        
        logger.info(f"ML Trading Agent started for {self.symbol}")
        
        try:
            while True:
                # Run trading cycle
                self.run_trading_cycle()
                
                # Wait for next cycle (3 minutes)
                time.sleep(60 * 3)
        except KeyboardInterrupt:
            logger.info("Trading agent stopped by user")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
        finally:
            # Clean up
            mt5.shutdown()
            logger.info("MT5 connection closed")
    
    def stop(self):
        """
        Stop the trading agent and close MT5 connection
        """
        try:
            # Close all positions
            self.close_all_trades()
            
            # Shutdown MT5
            mt5.shutdown()
            logger.info("Trading agent stopped, MT5 connection closed")
        except Exception as e:
            logger.error(f"Error while stopping agent: {e}")


# Example usage
if __name__ == "__main__":
    # Set up trading agent
    agent = MLTradingAgent(
        symbol="XAUUSD",
        lot_size=0.25,
        sl_percent=0.7,
        tp_percent=1.5,
        login=0,  # Replace with real login
        password="password",  # Replace with real password
        server="Broker-Demo"  # Replace with real server
    )
    
    # Start trading
    agent.start()