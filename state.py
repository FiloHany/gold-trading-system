from datetime import datetime, timedelta
from collections import deque

class TradingState:
    def __init__(self):
        self.pending_signals = {}
        self.signal_history = deque(maxlen=10)
        self.last_health_check = datetime.now()
        self.mt5_connected = False
        self.system_start = datetime.now()
        self.last_ema_signal = "NEUTRAL"
        self.last_rsi_status = "Neutral"

    def add_pending_signal(self, signal_id, signal_type):
        self.pending_signals[signal_id] = {
            "type": signal_type,
            "created": datetime.now(),
            "status": "pending"
        }

    def get_expired_signals(self):
        return [sid for sid, sig in self.pending_signals.items() 
                if (datetime.now() - sig["created"]).total_seconds() > 900]

    def clear_signal(self, signal_id):
        if signal_id in self.pending_signals:
            del self.pending_signals[signal_id]

state = TradingState()