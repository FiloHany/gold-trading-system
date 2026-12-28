from telethon import TelegramClient, events
from brokers import mt5_client
from config import config
from state import state
from strategies.news_analyzer import NewsAnalyzer
from logger import logger

class TelegramBot:
    def __init__(self):
        self.client = TelegramClient(
            'trading_bot_session', 
            config.TELEGRAM_API_ID, 
            config.TELEGRAM_API_HASH
        )
        self.news_analyzer = NewsAnalyzer()
        
        self.client.add_event_handler(
            self.handle_news_messages,
            events.NewMessage(chats=config.NEWS_SOURCE_CHANNEL)
        )
        
        self.client.add_event_handler(
            self.handle_confirmation,
            events.NewMessage(chats=config.REPORT_CHANNEL)
        )

    async def send_report(self, message, signal_id=None):
        """Send report with safe logging"""
        try:
            # Log sanitized message
            clean_msg = message.encode('ascii', 'replace').decode('ascii')
            logger.debug(f"Sending Telegram report: {clean_msg[:120]}...")
            
            sent_message = await self.client.send_message(
                config.REPORT_CHANNEL,
                message,
                parse_mode='HTML'
            )
            if signal_id:
                state.add_pending_signal(signal_id, "TRADE")
            return sent_message.id
        except Exception as e:
            logger.error(f"Report send failed: {str(e)}")
            return None

    async def handle_news_messages(self, event):
        try:
            message = event.raw_text.strip()
            logger.debug(f"News message received: {message[:100].encode('ascii', 'replace').decode('ascii')}...")
            
            if not self.is_news_relevant(message):
                return
                
            decision = await self.news_analyzer.analyze_news(message)
            report = f"📰 <b>News Alert</b>\n{message[:200]}...\n\n🏅 <b>Analysis:</b>\n🔍 {decision}"
            await self.send_report(report)
        except Exception as e:
            logger.error(f"News handling error: {str(e)}")

    async def handle_confirmation(self, event):
        try:
            msg = event.raw_text.strip().upper()
            if not event.is_reply or msg not in {"ENTER", "NO"}:
                return

            reply_to = await event.get_reply_message()
            signal_id = reply_to.id
            
            if msg == "ENTER":
                await self._process_trade_execution(signal_id, event)
            else:
                await self._process_trade_cancellation(signal_id, event)
                
            state.clear_signal(signal_id)
        except Exception as e:
            logger.error(f"Confirmation error: {str(e)}")

    async def _process_trade_execution(self, signal_id, event):
        """Handle ENTER command"""
        if signal_id not in state.pending_signals:
            await self.client.send_message(
                config.REPORT_CHANNEL,
                "⚠️ Expired Signal",
                reply_to=event.id
            )
            return
            
        signal_type = state.pending_signals[signal_id]["type"]
        success, result = mt5_client.execute_trade(signal_type)
        
        if success:
            response = f"✅ Executed {signal_type}\n⚡ ID: {signal_id}\n💰 {result}"
        else:
            response = f"❌ Failed {signal_type}\n⚡ ID: {signal_id}\n🚨 {result}"
        
        await self.client.send_message(
            config.REPORT_CHANNEL,
            response,
            reply_to=event.id
        )

    async def _process_trade_cancellation(self, signal_id, event):
        """Handle NO command"""
        await self.client.send_message(
            config.REPORT_CHANNEL,
            f"❌ Canceled\n⚡ ID: {signal_id}",
            reply_to=event.id
        )

    def is_news_relevant(self, message):
        return any(kw in message for kw in config.NEWS_KEYWORDS)

telegram_bot = TelegramBot()