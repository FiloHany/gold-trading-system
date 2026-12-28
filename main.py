import asyncio
from datetime import datetime
from config import config
from state import state
from brokers.mt5_client import mt5_client  # Correct import
import telegram
from strategies import ema_strategy, rsi_strategy

async def health_monitor():
    while True:
        state.mt5_connected = mt5_client.is_connected
        uptime = datetime.now() - state.system_start
        
        report = [
            "⚙️ <b>System Health Report</b>",
            f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"🔌 MT5 Connection: {'✅ Connected' if state.mt5_connected else '❌ Disconnected'}",
            f"⏳ Uptime: {str(uptime).split('.')[0]}",
            f"📈 Last EMA Signal: {state.last_ema_signal}",
            f"📊 Last RSI Status: {state.last_rsi_status}",
            f"🔄 Pending Signals: {len(state.pending_signals)}"
        ]
        
        await telegram.telegram_bot.send_report("\n".join(report))
        await asyncio.sleep(config.HEALTH_CHECK_INTERVAL)

async def signal_cleaner():
    while True:
        expired = state.get_expired_signals()
        for signal_id in expired:
            await telegram.telegram_bot.client.send_message(
                config.REPORT_CHANNEL,
                f"⏰ Signal Expired: {signal_id}",
                reply_to=signal_id
            )
            state.clear_signal(signal_id)
        await asyncio.sleep(60)

async def main():
    # Initialize core components
    try:
        mt5_success, error = mt5_client.initialize()  # Now matches method name
        if not mt5_success:
            print(f"MT5 Error: {error}")
            return
        
        await telegram.telegram_bot.client.start(config.TELEGRAM_PHONE)
        
        # Create strategy instances
        ema = ema_strategy.EMAStrategy()
        rsi = rsi_strategy.RSIStrategy()

        # Start background tasks
        asyncio.create_task(health_monitor())
        asyncio.create_task(signal_cleaner())
        
        # Main analysis loop
        while True:
            await ema.analyze()
            await rsi.analyze()
            await asyncio.sleep(60)
            
    except Exception as e:
        print(f"Fatal error: {str(e)}")
    finally:
        # Proper cleanup
        mt5_client.shutdown()  # Now using correct method name
        if telegram.telegram_bot.client.is_connected():
            await telegram.telegram_bot.client.disconnect()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Shutting down...")
