import pandas as pd
import hashlib
from datetime import datetime
from config import config
from state import state
from brokers.mt5_client import mt5_client  # Not MetaTrader5 module
import telegram
import numpy as np

class RSIStrategy:
    def __init__(self):
        self.rsi_colors = {"Oversold": "🟢", "Overbought": "🔴", "Neutral": "⚪"}

    async def analyze(self):
        rates = mt5_client.get_rates()
    
        # Add numpy array validation
        if rates is None or not isinstance(rates, np.ndarray) or rates.size < 200:
            return

        df = pd.DataFrame(rates)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(config.RSI_PERIOD).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(config.RSI_PERIOD).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        current_rsi = df['RSI'].iloc[-1]
        status = "Oversold" if current_rsi < 35 else "Overbought" if current_rsi > 65 else "Neutral"
        
        if status != state.last_rsi_status:
            await self._send_rsi_alert(current_rsi, status)
            state.last_rsi_status = status
            
            # Check for combined signal
            if status == "Overbought" and state.last_ema_signal == "SELL":
                await self._send_combined_alert()

    async def _send_rsi_alert(self, value, status):
        signal_id = hashlib.md5(f"{datetime.now()}".encode()).hexdigest()[:8]
        report = [
            f"📈 <b>RSI Status Alert</b>",
            f"🆔 Signal ID: {signal_id}",
            "",
            f"{self.rsi_colors[status]} {status} Condition Detected",
            f"📊 Current RSI: {value:.2f}",
            f"💰 Price: {mt5_client.get_current_price():.2f}",
            "",
            "<b>ACTION REQUIRED:</b>",
            "✅ ENTER - Confirm Trade",
            "❌ NO - Cancel Signal"
        ]
        await telegram.telegram_bot.send_report("\n".join(report), signal_id=signal_id)

    async def _send_combined_alert(self):
        signal_id = hashlib.md5(f"combined-{datetime.now()}".encode()).hexdigest()[:8]
        report = [
            "🚨 <b>Strong Combined Signal Detected</b> 🚨",
            f"🆔 Signal ID: {signal_id}",
            "",
            "📉 EMA Status: SELL",
            "📈 RSI Status: Overbought",
            f"💰 Price: {mt5_client.get_current_price():.2f}",
            "",
            "<b>HIGH PROBABILITY TRADE OPPORTUNITY</b>",
            "",
            "<b>ACTION REQUIRED:</b>",
            "✅ ENTER - Confirm Trade",
            "❌ NO - Cancel Signal"
        ]
        await telegram.telegram_bot.send_report("\n".join(report), signal_id=signal_id)