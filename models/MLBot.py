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
from collections import deque

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("gold_bot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class GoldTradingBot:
    def __init__(self, symbol="XAUUSD", timeframes=None, lot_size=0.01, 
                 sl_percent=0.7, tp_percent=1.5, model_path=None):
        """
        Initialize the Gold Trading Bot
        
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
        """
        self.symbol = symbol
        self.timeframes = timeframes or {
            '3min': mt5.TIMEFRAME_M3,
            '5min': mt5.TIMEFRAME_M5,
            '15min': mt5.TIMEFRAME_M15
        }
        self.lot_size = lot_size
        self.sl_percent = sl_percent
        self.tp_percent = tp_percent
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.last_prediction_time = None
        self.prediction_cooldown = 180  # seconds
        self.recent_trades = deque(maxlen=10)
        
        # For feature engineering
        self.lookback_periods = {
            '3min': 50,
            '5min': 30,
            '15min': 20
        }
        
        # Risk management
        self.max_trades_per_day = 5
        self.trades_today = 0
        self.last_day_checked = datetime.datetime.now().day
        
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
    
    def authenticate(self, login, password, server):
        """
        Authenticate with the MetaTrader 5 account
        """
        if not mt5.login(login, password, server):
            logger.error(f"Failed to login: {mt5.last_error()}")
            mt5.shutdown()
            return False
        
        account_info = mt5.account_info()
        if account_info is None:
            logger.error("Failed to get account info")
            return False
            
        logger.info(f"Logged in as {account_info.name}, balance: {account_info.balance}")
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
        df_features['body_to_range'] = df_features['body_size'] / df_features['candle_range']
        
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
        
        # Momentum indicators based on price action
        df_features['close_to_high'] = (df['high'] - df['close']) / df_features['candle_range']
        df_features['close_to_low'] = (df['close'] - df['low']) / df_features['candle_range']
        
        # Volatility based on price action
        df_features['volatility'] = df_features['candle_range'].rolling(window=5).std()
        
        # Relative position within recent range
        for window in [10, 20]:
            df_features[f'rel_position_{window}'] = (df['close'] - df['low'].rolling(window=window).min()) / \
                                                  (df['high'].rolling(window=window).max() - df['low'].rolling(window=window).min())
        
        # Higher timeframe context
        df_features['higher_tf_momentum'] = df['close'].diff(5).rolling(window=3).mean()
        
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
            Dictionary containing X_train, y_train, scaler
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
            
        joblib.dump(model, 'models/gold_trading_model.pkl')
        joblib.dump(scaler, 'models/gold_trading_scaler.pkl')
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
            model = joblib.load('models/gold_trading_model.pkl')
            scaler = joblib.load('models/gold_trading_scaler.pkl')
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
        
        # Combine features from all timeframes
        main_df = features_per_timeframe['3min']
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
        Make predictions based on current market data
        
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
            prediction = 1 if pred_proba[1] > 0.65 else (-1 if pred_proba[0] > 0.65 else 0)
            
            logger.info(f"Prediction: {prediction}, Probability: {pred_proba}")
            return prediction, pred_proba
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return 0, 0
    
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
    
    def open_trade(self, prediction):
        """
        Open a trade based on the prediction
        
        Parameters:
        -----------
        prediction : int
            Prediction (1 for buy, -1 for sell)
            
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
        
        # Check if prediction is valid
        if prediction not in [1, -1]:
            logger.info("No trade signal")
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
            "comment": "Gold Trading Bot",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send trade request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to send order: {result.retcode}, comment: {result.comment}")
            return 0
            
        logger.info(f"Trade opened: {'BUY' if prediction == 1 else 'SELL'} {self.lot_size} {self.symbol} at {current_price}, SL: {stop_loss}, TP: {take_profit}")
        
        # Update daily trade count
        self.trades_today += 1
        
        # Add to recent trades
        self.recent_trades.append({
            'time': datetime.datetime.now(),
            'ticket': result.order,
            'type': 'BUY' if prediction == 1 else 'SELL',
            'price': current_price,
            'sl': stop_loss,
            'tp': take_profit
        })
        
        return result.order
    
    def modify_trade(self, ticket, new_sl=None, new_tp=None):
        """
        Modify an existing trade
        
        Parameters:
        -----------
        ticket : int
            Trade ticket number
        new_sl : float
            New stop loss level
        new_tp : float
            New take profit level
            
        Returns:
        --------
        bool
            True if modification was successful, False otherwise
        """
        # Get position info
        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.error(f"Failed to get position {ticket}: {mt5.last_error()}")
            return False
            
        position = position[0]
        
        # Prepare modification request
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": ticket,
            "sl": new_sl if new_sl is not None else position.sl,
            "tp": new_tp if new_tp is not None else position.tp
        }
        
        # Send modification request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to modify position {ticket}: {result.retcode}, comment: {result.comment}")
            return False
            
        logger.info(f"Position {ticket} modified: SL = {new_sl}, TP = {new_tp}")
        return True
    
    def close_trade(self, ticket):
        """
        Close an existing trade
        
        Parameters:
        -----------
        ticket : int
            Trade ticket number
            
        Returns:
        --------
        bool
            True if closing was successful, False otherwise
        """
        # Get position info
        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.error(f"Failed to get position {ticket}: {mt5.last_error()}")
            return False
            
        position = position[0]
        
        # Get current price
        symbol_info = mt5.symbol_info_tick(position.symbol)
        if symbol_info is None:
            logger.error(f"Failed to get {position.symbol} info: {mt5.last_error()}")
            return False
            
        # Determine close price
        close_price = symbol_info.bid if position.type == mt5.POSITION_TYPE_BUY else symbol_info.ask
        
        # Prepare close request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if position.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY,
            "position": ticket,
            "price": close_price,
            "deviation": 10,
            "magic": 123456,
            "comment": "Close trade",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send close request
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Failed to close position {ticket}: {result.retcode}, comment: {result.comment}")
            return False
            
        logger.info(f"Position {ticket} closed at {close_price}")
        return True
    
    def close_all_trades(self):
        """
        Close all open trades
        
        Returns:
        --------
        int
            Number of trades closed
        """
        # Get all open positions
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            logger.error(f"Failed to get positions: {mt5.last_error()}")
            return 0
            
        # Close each position
        closed_count = 0
        for position in positions:
            if self.close_trade(position.ticket):
                closed_count += 1
                
        logger.info(f"Closed {closed_count} positions")
        return closed_count
    
    def get_open_trades(self):
        """
        Get all open trades
        
        Returns:
        --------
        list
            List of open trades
        """
        # Get all open positions
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            logger.error(f"Failed to get positions: {mt5.last_error()}")
            return []
            
        # Convert to list of dictionaries
        trades = []
        for position in positions:
            trades.append({
                'ticket': position.ticket,
                'type': 'BUY' if position.type == mt5.POSITION_TYPE_BUY else 'SELL',
                'volume': position.volume,
                'open_price': position.price_open,
                'current_price': position.price_current,
                'profit': position.profit,
                'sl': position.sl,
                'tp': position.tp
            })
            
        return trades
    
    def manage_risk(self):
        """
        Manage risk by adjusting stop loss and take profit levels
        
        Returns:
        --------
        bool
            True if risk management was successful, False otherwise
        """
        # Get all open positions
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return False
            
        for position in positions:
            # Check if position is profitable
            if position.profit > 0:
                # Calculate trailing stop loss
                if position.type == mt5.POSITION_TYPE_BUY:
                    new_sl = position.price_current * 0.995  # 0.5% below current price
                    if new_sl > position.sl:
                        self.modify_trade(position.ticket, new_sl=new_sl)
                else:
                    new_sl = position.price_current * 1.005  # 0.5% above current price
                    if new_sl < position.sl or position.sl == 0:
                        self.modify_trade(position.ticket, new_sl=new_sl)
                        
        return True
    
    def initialize(self, login=None, password=None, server=None):
        """
        Initialize the trading bot
        
        Parameters:
        -----------
        login : int
            MT5 account login
        password : str
            MT5 account password
        server : str
            MT5 server name
            
        Returns:
        --------
        bool
            True if initialization was successful, False otherwise
        """
        # Initialize MT5
        if not self.initialize_mt5():
            return False
            
        # Login if credentials provided
        if login and password and server:
            if not self.authenticate(login, password, server):
                return False
        
        # Load or train model
        if self.model_path:
            self.model, self.scaler, self.feature_columns = self.load_model()
            if self.model is None:
                logger.warning("Failed to load model from disk. Will train a new model.")
                self.model_path = None
        
        if not self.model_path:
            # Prepare training data
            training_data = self.prepare_training_data()
            if training_data is None:
                logger.error("Failed to prepare training data")
                return False
                
            # Train model
            self.model = self.train_model(training_data['X_train'], training_data['y_train'])
            self.scaler = training_data['scaler']
            self.feature_columns = training_data['feature_columns']
            
            # Save model
            self.save_model(self.model, self.scaler, self.feature_columns)
        
        logger.info("Bot initialized successfully")
        return True
    
    def run(self, login=None, password=None, server=None):
        """
        Run the trading bot
        
        Parameters:
        -----------
        login : int
            MT5 account login
        password : str
            MT5 account password
        server : str
            MT5 server name
        """
        # Initialize the bot
        if not self.initialize(login, password, server):
            logger.error("Failed to initialize bot")
            return
            
        logger.info("Starting trading loop")
        
        try:
            while True:
                # Check if it's time to make a prediction
                current_time = datetime.datetime.now()
                
                # Make prediction every 3 minutes
                if (self.last_prediction_time is None or 
                    (current_time - self.last_prediction_time).total_seconds() >= self.prediction_cooldown):
                    
                    # Make prediction
                    prediction, probability = self.predict()
                    
                    # Open trade if prediction is strong enough
                    if prediction != 0:
                        self.open_trade(prediction)
                        
                    self.last_prediction_time = current_time
                
                # Manage risk for open trades
                self.manage_risk()
                
                # Sleep for a short time
                time.sleep(5)
                
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
        except Exception as e:
            logger.error(f"Error in trading loop: {e}")
        finally:
            # Close all trades and shut down MT5
            self.close_all_trades()
            mt5.shutdown()
            logger.info("Bot shutdown complete")

def main():
    """
    Main function to run the Gold Trading Bot
    """
    # Create bot instance
    bot = GoldTradingBot(
        symbol="XAUUSD",
        lot_size=0.3,
        sl_percent=0.7,
        tp_percent=1.5,
        model_path=None  # Set to None to train a new model, or provide path to load existing model
    )
    
    # Run the bot
    # Replace with your MT5 account credentials
    bot.run(login=0, password="REDACTED", server="MetaQuotes-Demo")

if __name__ == "__main__":
    main()