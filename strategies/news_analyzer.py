import asyncio
from datetime import datetime
import re
import sys
import io
from telethon import TelegramClient, events
from openai import AsyncOpenAI
import logging
import os
import glob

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
        logging.StreamHandler(stream=sys.stdout)
    ]
)
logger = logging.getLogger("trading_bot")

# Configuration
class Config:
    # Telegram configuration
    TELEGRAM_API_ID = 0
    TELEGRAM_API_HASH = "REDACTED"
    TELEGRAM_PHONE = "REDACTED"
    
    # Channel IDs
    NEWS_SOURCE_CHANNEL = -4647099631
    SIGNAL_CHANNEL = -4505165286
    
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
        self.auth_event = asyncio.Event()
        
        # Clean up old session files
        self._cleanup_old_sessions()
        
        # Initialize Telegram clients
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
        
        # Initialize OpenAI client
        self.ai_client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.config.OPENROUTER_API_KEY
        )
        
        # Set up message handler
        self.monitor_client.add_event_handler(
            self.handle_news_message,
            events.NewMessage(chats=self.config.NEWS_SOURCE_CHANNEL)
        )

    def _cleanup_old_sessions(self):
        """Clean up old session files"""
        try:
            print("Cleaning up old session files...")
            session_patterns = ['news_monitor_session*.session*', 'signal_sender_session*.session*']
            for pattern in session_patterns:
                for file in glob.glob(pattern):
                    try:
                        os.remove(file)
                        print(f"Removed old session file: {file}")
                    except Exception as e:
                        print(f"Could not remove {file}: {str(e)}")
        except Exception as e:
            print(f"Error during session cleanup: {str(e)}")

    async def _handle_auth(self, client, client_name):
        """Handle Telegram authentication"""
        try:
            if not await client.is_user_authorized():
                print(f"\n=== {client_name} Authentication Required ===")
                print("1. You will receive a code on your Telegram app")
                print("2. Please enter the code when prompted")
                print("3. The system will wait for your input")
                print("=====================================\n")
                
                await client.send_code_request(self.config.TELEGRAM_PHONE)
                print("\nCode request sent. Please check your Telegram app.")
                
                try:
                    code = input("\nEnter the verification code: ").strip()
                    await client.sign_in(self.config.TELEGRAM_PHONE, code)
                    print(f"\n✓ {client_name} authentication successful!")
                    return True
                except Exception as e:
                    print(f"\n✗ Authentication error: {str(e)}")
                    return False
            else:
                print(f"\n✓ {client_name} already authenticated")
                return True
        except Exception as e:
            print(f"\n✗ Authentication error: {str(e)}")
            return False

    async def start(self):
        """Start the bot with enhanced error handling"""
        try:
            print("\nInitializing Telegram connections...")
            
            # Connect and authenticate monitor client
            await self.monitor_client.connect()
            if not await self._handle_auth(self.monitor_client, "News Monitor"):
                raise Exception("News monitor authentication failed")
            
            # Connect and authenticate signal client
            await self.signal_client.connect()
            if not await self._handle_auth(self.signal_client, "Signal Sender"):
                raise Exception("Signal sender authentication failed")
            
            print("\n✓ All systems initialized successfully")
            logger.info("Trading bot started successfully")
            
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
                logger.info("Health check completed successfully")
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