# import pandas as pd
# import hashlib
# import numpy as np
# from datetime import datetime
# from config import config
# from state import state
# from brokers.mt5_client import mt5_client
# import telegram

# class EMAStrategy:
#     def __init__(self):
#         self.ema_colors = {5: "🟢", 8: "🔵", 13: "🔴"}
#         self.signal_colors = {"BUY": "🟢", "SELL": "🔴", "NEUTRAL": "⚪"}

#     async def analyze(self):
#         try:
#             rates = mt5_client.get_rates()
            
#             # Proper numpy array validation
#             if rates is None or not isinstance(rates, np.ndarray) or rates.size < 200:
#                 return

#             df = pd.DataFrame(rates)
#             self._calculate_emas(df)
#             current_signal = self._detect_signal(df)
            
#             if current_signal != state.last_ema_signal:
#                 await self._send_crossover_alert(df, current_signal)
#                 state.last_ema_signal = current_signal

#         except Exception as e:
#             await telegram.telegram_bot.send_report(
#                 f"⚠️ EMA Strategy Error: {str(e)[:200]}"
#             )

#     def _calculate_emas(self, df):
#         for period in config.EMA_PERIODS:
#             df[f'EMA_{period}'] = df['close'].ewm(
#                 span=period, 
#                 adjust=False
#             ).mean()

#     def _detect_signal(self, df):
#         try:
#             if len(df) < 3: 
#                 return "NEUTRAL"
                
#             idx = -2
#             ema_values = {
#                 'EMA_5': df.iloc[idx]['EMA_5'],
#                 'EMA_8': df.iloc[idx]['EMA_8'],
#                 'EMA_13': df.iloc[idx]['EMA_13']
#             }
            
#             if any(pd.isnull(val) for val in ema_values.values()):
#                 return "NEUTRAL"

#             if ema_values['EMA_5'] > ema_values['EMA_8'] > ema_values['EMA_13']:
#                 return "BUY"
#             if ema_values['EMA_13'] > ema_values['EMA_8'] > ema_values['EMA_5']:
#                 return "SELL"
                
#             return "NEUTRAL"
            
#         except (IndexError, KeyError) as e:
#             return "NEUTRAL"

#     async def _send_crossover_alert(self, df, signal):
#         try:
#             signal_id = hashlib.md5(f"{datetime.now()}".encode()).hexdigest()[:8]
#             ordered = sorted(config.EMA_PERIODS, reverse=(signal == "SELL"))
#             current_price = mt5_client.get_current_price()
            
#             report = [
#                 f"📊 <b>EMA Crossover Alert ({signal})</b>",
#                 f"🆔 Signal ID: {signal_id}",
#                 "",
#                 "<b>EMA Values:</b>",
#                 *[f"{self.ema_colors[p]} EMA {p}: {df[f'EMA_{p}'].iloc[-1]:.2f}" for p in ordered],
#                 "",
#                 f"💰 Current Price: {current_price:.2f}",
#                 f"⏳ Valid for {config.CONFIRMATION_TIMEOUT//60} minutes",
#                 "",
#                 "<b>ACTION REQUIRED:</b>",
#                 "✅ ENTER - Confirm Trade",
#                 "❌ NO - Cancel Signal"
#             ]
            
#             await telegram.telegram_bot.send_report("\n".join(report), signal_id=signal_id)
            
#         except Exception as e:
#             await telegram.telegram_bot.send_report(
#                 f"⚠️ EMA Alert Error: {str(e)[:200]}"
#             )


import asyncio
from datetime import datetime
import re
import sys
import io
from telethon import TelegramClient, events
from openai import AsyncOpenAI
import logging

# Fix encoding issues for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Configure logging with UTF-8 encoding
class UTF8FileHandler(logging.FileHandler):
    def __init__(self, filename, mode='a', encoding='utf-8', delay=False):
        super().__init__(filename, mode, encoding, delay)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        UTF8FileHandler("trading_bot.log"),
        logging.StreamHandler(stream=sys.stdout)  # Use the UTF-8 encoded stdout
    ]
)
logger = logging.getLogger("trading_bot")

# Configuration
class Config:
    # Telegram configuration
    TELEGRAM_API_ID = 0  # Replace with your API ID
    TELEGRAM_API_HASH = "REDACTED"  # Replace with your API hash
    TELEGRAM_PHONE = "REDACTED"  # Replace with your phone number
    
    # Channel IDs
    NEWS_SOURCE_CHANNEL = -1001553353663  # Replace with news channel ID
    SIGNAL_CHANNEL = -4505165286 # Replace with signal channel ID
    
    # OpenRouter API configuration
    OPENROUTER_API_KEY = "REDACTED"
    
    # News keywords for filtering (both English and Arabic)
    NEWS_KEYWORDS = [
        "ذهب", "gold", "XAUUSD", "XAU/USD", "دولار", "dollar", "USD", 
        "الفيدرالي", "Federal", "Fed", "Powell", "rates", "معدلات", "الفائدة",
        "inflation", "التضخم", "NFP", "وظائف", "jobs", "البطالة", "unemployment",
        "المعادن", "metals", "treasury", "الخزانة", "bonds", "السندات", "DXY",
        "interest", "CPI", "مؤشر", "أسعار", "المستهلك", "اقتصاد", "economy",
        "بنك", "bank", "central", "مركزي", "reserve", "احتياطي"
    ]

    # Additional words that indicate market importance
    MARKET_INDICATORS = [
        "يسجل", "ارتفاع", "انخفاض", "صعود", "هبوط", "تراجع", "يرتفع", "ينخفض",
        "increase", "decrease", "rises", "falls", "higher", "lower", "record",
        "أعلى", "أدنى", "مستوى", "قياسي", "level", "peak", "bottom"
    ]


class TradingBot:
    def __init__(self):
        self.config = Config()
        self.system_start = datetime.now()
        
        # Initialize Telegram client
        self.monitor_client = TelegramClient(
            'news_monitor_session', 
            self.config.TELEGRAM_API_ID, 
            self.config.TELEGRAM_API_HASH
        )
        
        self.signal_client = TelegramClient(
            'signal_sender_session', 
            self.config.TELEGRAM_API_ID, 
            self.config.TELEGRAM_API_HASH
        )
        
        # Initialize OpenAI client (via OpenRouter)
        self.ai_client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.config.OPENROUTER_API_KEY
        )
        
        # Set up message handler
        self.monitor_client.add_event_handler(
            self.handle_news_message,
            events.NewMessage(chats=self.config.NEWS_SOURCE_CHANNEL)
        )

    async def start(self):
        """Start the bot"""
        try:
            logger.info("Starting Trading Bot...")
            
            await self.monitor_client.start(self.config.TELEGRAM_PHONE)
            logger.info("News monitor client started")
            
            await self.signal_client.start(self.config.TELEGRAM_PHONE)
            logger.info("Signal client started")
            
            # Start background health check
            asyncio.create_task(self.health_check())
            
            # Keep the bot running
            await self.monitor_client.run_until_disconnected()
        except Exception as e:
            logger.error(f"Error starting bot: {str(e)}")
            raise

    async def health_check(self):
        """Send periodic health reports"""
        while True:
            try:
                uptime = datetime.now() - self.system_start
                
                report = [
                    "⚙️ <b>System Health Report</b>",
                    f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    f"⏳ Uptime: {str(uptime).split('.')[0]}"
                ]
                
                await self.signal_client.send_message(
                    self.config.SIGNAL_CHANNEL,
                    "\n".join(report),
                    parse_mode='html'
                )
            except Exception as e:
                logger.error(f"Health check error: {str(e)}")
            
            await asyncio.sleep(3600 * 6)  # Check every 6 hours

    def is_news_relevant(self, message):
        """Check if the news message contains relevant keywords"""
        # Primary check for financial keywords
        has_financial_keyword = any(keyword.lower() in message.lower() for keyword in self.config.NEWS_KEYWORDS)
        
        # Secondary check for market indicators
        has_market_indicator = any(indicator.lower() in message.lower() for indicator in self.config.MARKET_INDICATORS)
        
        # Direct gold or USD references are always relevant
        direct_relevance = any(keyword.lower() in message.lower() for keyword in ["ذهب", "gold", "دولار", "dollar", "XAUUSD"])
        
        # Either direct relevance or both financial keyword and market indicator
        return direct_relevance or (has_financial_keyword and has_market_indicator)

    async def analyze_news(self, message):
        """Analyze news using GPT to determine gold trading impact"""
        try:
            response = await self.ai_client.chat.completions.create(
                model="openai/gpt-3.5-turbo",
                messages=[{
                    "role": "system",
                    "content": """أنت محلل مالي خبير في سوق الذهب (XAUUSD) والأسواق المالية العالمية. مهمتك هي:

1. تحليل الأخبار الاقتصادية وتقييم تأثيرها المباشر على سعر الذهب
2. تحديد اتجاه محتمل للذهب بناءً على هذه الأخبار
3. تقديم نصيحة واضحة للتداول مع سبب مختصر

قواعد العلاقة بين الدولار والذهب:
- قوة الدولار الأمريكي ↑ = سعر الذهب ↓ (SELL)
- ضعف الدولار الأمريكي ↓ = سعر الذهب ↑ (BUY)
- توترات جيوسياسية ↑ = الطلب على الملاذات الآمنة ↑ = سعر الذهب ↑ (BUY)
- أسعار الفائدة ↑ = تكلفة الاحتفاظ بالذهب ↑ = سعر الذهب ↓ (SELL)
- توقعات التضخم ↑ = قيمة الملاذات الآمنة ↑ = سعر الذهب ↑ (BUY)

حلل الخبر بدقة وأجب بالصيغة التالية:

1️⃣ تلخيص الخبر: (1-2 جملة)
2️⃣ التأثير المتوقع: (توضيح مختصر لتأثير الخبر)
3️⃣ توصية التداول: (واحدة فقط)
   - BUY: شراء الذهب
   - SELL: بيع الذهب
   - NEUTRAL: تأثير متوازن/غير واضح على الذهب
   - NO_GOLD_IMPACT: الخبر لا يؤثر على الذهب

4️⃣ السبب: (سبب التوصية في جملة واحدة)
5️⃣ قوة التأثير: (ضعيف/متوسط/قوي)

اختم إجابتك في السطر الأخير بتنسيق:
'القرار: [BUY/SELL/NEUTRAL/NO_GOLD_IMPACT]'
"""
                }, {
                    "role": "user",
                    "content": message
                }],
                temperature=0.2,
                max_tokens=1000
            )
            analysis = response.choices[0].message.content.strip()
            
            # Extract the decision from the last line
            decision_match = re.search(r'القرار:\s*([A-Z_]+)$', analysis, re.MULTILINE)
            if decision_match:
                decision = decision_match.group(1).strip()
            else:
                logger.warning(f"Could not extract decision from analysis: {analysis[-100:]}")
                decision = "NEUTRAL"
                
            return analysis, decision
            
        except Exception as e:
            logger.error(f"Analysis error: {str(e)}")
            return "فشل تحليل الخبر. خطأ تقني.", "ERROR"

    async def handle_news_message(self, event):
        """Handle incoming news messages"""
        try:
            message = event.raw_text.strip()
            message_id = event.id
            
            # Log snippet of the message (safe logging)
            safe_message = message[:100] + ("..." if len(message) > 100 else "")
            logger.info(f"News received: {safe_message}")
            
            # Skip irrelevant messages
            if not self.is_news_relevant(message):
                logger.info("Message not relevant to trading - skipping")
                return
            
            logger.info("Message is relevant - analyzing impact on gold...")
            
            # Analyze the news
            analysis, decision = await self.analyze_news(message)
            
            # Prepare the signal message
            if decision == "NO_GOLD_IMPACT":
                emoji = "ℹ️"
                title = "تحليل الأسواق"
            elif decision == "BUY":
                emoji = "🟢"
                title = "إشارة شراء الذهب"
            elif decision == "SELL":
                emoji = "🔴"
                title = "إشارة بيع الذهب"
            else:  # NEUTRAL or ERROR
                emoji = "⚪"
                title = "تحليل الذهب"
            
            # Create a clean message preview
            message_preview = message[:300] + ("..." if len(message) > 300 else "")
            
            report = f"{emoji} <b>{title}</b>\n\n"
            report += f"<b>الخبر:</b>\n{message_preview}\n\n"
            report += f"<b>التحليل:</b>\n{analysis}"
            
            # Send the signal
            sent_message = await self.signal_client.send_message(
                self.config.SIGNAL_CHANNEL,
                report,
                parse_mode='html'
            )
            
            logger.info(f"Signal sent: {decision} (message ID: {sent_message.id})")
            
        except Exception as e:
            logger.error(f"Message handling error: {str(e)}")


async def main():
    try:
        bot = TradingBot()
        await bot.start()
    except Exception as e:
        logger.critical(f"Fatal error in main: {str(e)}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutting down by user request...")
    except Exception as e:
        logger.critical(f"Fatal error: {str(e)}")