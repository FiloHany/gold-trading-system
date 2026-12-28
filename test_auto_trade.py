import unittest
from unittest.mock import Mock, patch
import pandas as pd
import logging
import sys

# Assuming Auto_trade.py has a main class or functions to test
# Here, we'll mock its structure based on the thinking trace
class AutoTrade:
    def __init__(self):
        self.max_retries = 3
        self.tp_trade_count = 2
        self.logger = logging.getLogger("AutoTrade")
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        self.logger.addHandler(handler)

    def connect_mt5(self, login, password, server):
        # Simulated MT5 connection
        if login == "valid_login" and password == "valid_password" and server == "valid_server":
            self.logger.info("MT5 connected successfully.")
            return True
        self.logger.error("MT5 connection failed.")
        return False

    def retry_connect(self):
        for attempt in range(self.max_retries):
            if self.connect_mt5("invalid", "invalid", "invalid"):
                return True
            self.logger.info(f"Retry attempt {attempt + 1}")
        return False

    def get_market_data(self, bars=300):
        # Simulated market data retrieval
        if bars >= 201:
            self.logger.info(f"Retrieved {bars} bars of data.")
            # Mock OHLC data
            return pd.DataFrame({
                'close': [100 + i * 0.1 for i in range(bars)]
            })
        self.logger.error("Insufficient data retrieved.")
        return None

    def calculate_emas(self, data):
        # Simplified EMA calculation
        ema5 = data['close'].ewm(span=5).mean().iloc[-1]
        ema8 = data['close'].ewm(span=8).mean().iloc[-1]
        ema13 = data['close'].ewm(span=13).mean().iloc[-1]
        ema50 = data['close'].ewm(span=50).mean().iloc[-1]
        ema200 = data['close'].ewm(span=200).mean().iloc[-1]
        return {"EMA5": ema5, "EMA8": ema8, "EMA13": ema13, "EMA50": ema50, "EMA200": ema200}

    def detect_market_state(self, emas):
        if emas["EMA5"] > emas["EMA8"] > emas["EMA13"] > emas["EMA50"] > emas["EMA200"]:
            self.logger.info("Market state: BULLISH")
            return "BULLISH"
        elif emas["EMA5"] < emas["EMA8"] < emas["EMA13"] < emas["EMA50"] < emas["EMA200"]:
            self.logger.info("Market state: BEARISH")
            return "BEARISH"
        else:
            self.logger.info("Market state: OCCASIONAL")
            return "OCCASIONAL"

    def manage_trades(self, market_state, current_positions):
        if market_state == "BULLISH" and len(current_positions) < self.tp_trade_count:
            self.logger.info(f"Opening {self.tp_trade_count - len(current_positions)} BUY positions.")
            return [{"type": "BUY", "tp": 30}] * (self.tp_trade_count - len(current_positions))
        elif market_state == "BEARISH" and len(current_positions) < self.tp_trade_count:
            self.logger.info(f"Opening {self.tp_trade_count - len(current_positions)} SELL positions.")
            return [{"type": "SELL", "tp": 30}] * (self.tp_trade_count - len(current_positions))
        return []

    def detect_crossover(self, ema50_prev, ema200_prev, ema50_curr, ema200_curr):
        if ema50_prev < ema200_prev and ema50_curr > ema200_curr:
            self.logger.info("Bullish EMA crossover detected.")
            return "BULLISH_CROSS"
        elif ema50_prev > ema200_prev and ema50_curr < ema200_curr:
            self.logger.info("Bearish EMA crossover detected.")
            return "BEARISH_CROSS"
        return None

    def check_momentum(self, rsi):
        if 50 <= rsi <= 70:
            self.logger.info("Momentum confirms bullish trend.")
            return "BULLISH"
        elif 30 <= rsi <= 50:
            self.logger.info("Momentum confirms bearish trend.")
            return "BEARISH"
        self.logger.info("Momentum does not confirm trend.")
        return None

import io
import logging
# Test cases
class TestAutoTrade(unittest.TestCase):
    def setUp(self):
        self.trader = AutoTrade()
        self.log_stream = io.StringIO()  # Create an in-memory text buffer
        handler = logging.StreamHandler(self.log_stream)  # Set StringIO as the stream
        self.trader.logger.handlers = [handler]  # Replace existing handlers

        
    ### Test Case 1: Connection and Initialization
    def test_successful_connection(self):
        result = self.trader.connect_mt5("valid_login", "valid_password", "valid_server")
        self.assertTrue(result)
        self.assertIn("MT5 connected successfully.", self.trader.logger.handlers[0].stream.getvalue())

    def test_failed_connection_with_retry(self):
        result = self.trader.retry_connect()
        self.assertFalse(result)
        output = self.trader.logger.handlers[0].stream.getvalue()
        self.assertIn("MT5 connection failed.", output)
        self.assertIn("Retry attempt 3", output)

    ### Test Case 2: Market Data Retrieval
    def test_successful_data_retrieval(self):
        data = self.trader.get_market_data(300)
        self.assertIsNotNone(data)
        self.assertEqual(len(data), 300)
        self.assertIn("Retrieved 300 bars of data.", self.trader.logger.handlers[0].stream.getvalue())

    def test_insufficient_data_retrieval(self):
        data = self.trader.get_market_data(200)
        self.assertIsNone(data)
        self.assertIn("Insufficient data retrieved.", self.trader.logger.handlers[0].stream.getvalue())

    ### Test Case 3: EMA Calculation and Market State Detection
    def test_bullish_market_state(self):
        data = pd.DataFrame({'close': [100 + i * 0.1 for i in range(300)]})
        emas = self.trader.calculate_emas(data)
        state = self.trader.detect_market_state(emas)
        self.assertEqual(state, "BULLISH")
        self.assertIn("Market state: BULLISH", self.trader.logger.handlers[0].stream.getvalue())

    def test_bearish_market_state(self):
        data = pd.DataFrame({'close': [100 - i * 0.1 for i in range(300)]})
        emas = self.trader.calculate_emas(data)
        state = self.trader.detect_market_state(emas)
        self.assertEqual(state, "BEARISH")
        self.assertIn("Market state: BEARISH", self.trader.logger.handlers[0].stream.getvalue())

    def test_occasional_market_state(self):
        data = pd.DataFrame({'close': [100] * 300})  # Flat data
        emas = self.trader.calculate_emas(data)
        state = self.trader.detect_market_state(emas)
        self.assertEqual(state, "OCCASIONAL")
        self.assertIn("Market state: OCCASIONAL", self.trader.logger.handlers[0].stream.getvalue())

    ### Test Case 4: Trade Management
    def test_open_buy_positions_bullish(self):
        trades = self.trader.manage_trades("BULLISH", [])
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0]["type"], "BUY")
        self.assertIn("Opening 2 BUY positions.", self.trader.logger.handlers[0].stream.getvalue())

    def test_open_sell_positions_bearish(self):
        trades = self.trader.manage_trades("BEARISH", [])
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0]["type"], "SELL")
        self.assertIn("Opening 2 SELL positions.", self.trader.logger.handlers[0].stream.getvalue())

    def test_max_positions_limit(self):
        trades = self.trader.manage_trades("BULLISH", [{"type": "BUY"}] * 2)
        self.assertEqual(len(trades), 0)

    ### Test Case 5: EMA Crossover Detection
    def test_bullish_crossover(self):
        crossover = self.trader.detect_crossover(ema50_prev=99, ema200_prev=100, ema50_curr=101, ema200_curr=100)
        self.assertEqual(crossover, "BULLISH_CROSS")
        self.assertIn("Bullish EMA crossover detected.", self.trader.logger.handlers[0].stream.getvalue())

    def test_bearish_crossover(self):
        crossover = self.trader.detect_crossover(ema50_prev=101, ema200_prev=100, ema50_curr=99, ema200_curr=100)
        self.assertEqual(crossover, "BEARISH_CROSS")
        self.assertIn("Bearish EMA crossover detected.", self.trader.logger.handlers[0].stream.getvalue())

    ### Test Case 6: Error Handling (Simulated here with logging)
    # Note: Real error handling would depend on MT5 API exceptions, mocked here
    def test_error_handling_placeholder(self):
        with patch.object(self.trader.logger, 'error') as mock_log:
            self.trader.connect_mt5("invalid", "invalid", "invalid")
            mock_log.assert_called_with("MT5 connection failed.")

    ### Test Case 7: Momentum Alignment
    def test_momentum_confirms_bullish(self):
        result = self.trader.check_momentum(60)
        self.assertEqual(result, "BULLISH")
        self.assertIn("Momentum confirms bullish trend.", self.trader.logger.handlers[0].stream.getvalue())

    def test_momentum_does_not_confirm(self):
        result = self.trader.check_momentum(80)
        self.assertIsNone(result)
        self.assertIn("Momentum does not confirm trend.", self.trader.logger.handlers[0].stream.getvalue())

if __name__ == "__main__":
    unittest.main()