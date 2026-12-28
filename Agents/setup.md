MT5 Trading System Setup Guide
This guide will help you set up and run the MT5 trading system successfully.
Prerequisites

MetaTrader 5 Terminal

Download and install MetaTrader 5
Set up a demo or live account
Ensure terminal is running before starting the trading system


Python Environment

Python 3.8+ recommended
Required packages (install via pip):
pip install langchain langchain-core langchain-openai langgraph MetaTrader5 pandas pydantic



API Keys

For OpenAI models, set your API key as environment variable:
export OPENAI_API_KEY=your_api_key_here

Or alternatively use free models like Ollama by modifying the model configuration



File Structure
Ensure all these files are in the same directory:

mt5_trading_tool.py - Core trading functions and tools
mt5_trading_agent.py - LangGraph-based trading agent
mt5_trading_cli.py - Command-line interface

Running the System
Method 1: Using the CLI

Start MetaTrader 5 and log in to your account
Open a terminal or command prompt
Navigate to the directory containing the MT5 trading scripts
Run the CLI:
python mt5_trading_cli.py

Inside the CLI:

Type connect to connect to MT5
Type analyze to analyze the current market
Type positions to check current positions
Type help to see all available commands



Method 2: With Command-line Arguments
For automated startup:
python mt5_trading_cli.py --symbol XAUUSD --timeframe 15 --auto --interval 300
This will:

Set trading symbol to XAUUSD
Set timeframe to M15
Start auto trading immediately
Use 300 seconds (5 minutes) interval between analyses

Method 3: Running the Agent Directly
For a fully automated trading agent:
python mt5_trading_agent.py
This will:

Connect to MT5
Run the trading workflow based on the LangGraph system
Automatically analyze markets and execute trades

Common Commands
Once in the CLI interface, you can use these commands:

connect - Connect to MT5 platform
analyze [symbol] [timeframe] - Analyze market conditions
positions [symbol] - Check open positions
buy [volume] [tp_pips] [sl_pips] - Place buy order
sell [volume] [tp_pips] [sl_pips] - Place sell order
close [buy|sell|all] - Close open positions
auto [interval] - Start automatic trading
stop - Stop automatic trading
status - Display current system status
symbol [new_symbol] - Change trading symbol
timeframe [minutes] - Change timeframe
exit or quit - Exit the CLI

Troubleshooting
Connection Issues
If you encounter connection problems:

Ensure MetaTrader 5 is running
Check if your login credentials are correct
Verify your MT5 terminal has API access enabled:

Tools > Options > Expert Advisors > Allow WebRequest for listed URL
Add "localhost" to the allowed URLs



Trading Issues
If trades aren't executing:

Check if your account has sufficient balance
Verify symbol names match exactly what's in MT5
Make sure the market is open for the symbols you're trading
Check the log files for detailed error messages:

mt5_cli_YYYYMMDD.log
mt5_agent_YYYYMMDD.log
mt5_trading_YYYYMMDD.log



Customizing the System
To modify trading parameters:

For risk management:

Edit default lot sizes in the place_buy_order and place_sell_order functions
Adjust default TP/SL pips in those same functions


For trading strategy:

Edit the analysis logic in get_market_data method in mt5_trading_tool.py
Modify the determine_strategy function in mt5_trading_agent.py


For system behavior:

Adjust the trading interval in the do_auto method
Change the default symbol and timeframe in the TradingState class



Safety Considerations

Start with a demo account until you're confident the system works as expected
Start with small trade sizes to minimize risk
Monitor the system during initial runs to ensure it behaves correctly
Use appropriate stop losses to protect your account balance
