# mt5_trading_cli.py
import asyncio
import argparse
import cmd
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage
from mt5_trading_tool import (
    mt5_tools, connect_mt5_tool, get_market_data_tool, 
    place_order_tool, close_positions_tool, get_positions_tool
)
from mt5_trading_agent import TradingState, connect_to_mt5, analyze_market, check_positions

# Set up logging
logging.basicConfig(
    filename=f'mt5_cli_{time.strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

class MT5TradingCLI(cmd.Cmd):
    """Command Line Interface for MT5 Trading System"""
    
    intro = "Welcome to the MT5 Trading CLI. Type help or ? to list commands.\n"
    prompt = "(mt5) "
    
    def __init__(self):
        super().__init__()
        self.state = TradingState()
        self.connected = False
        self.auto_trading = False
        
    def do_connect(self, arg):
        """Connect to MT5 trading platform"""
        if self.connected:
            print("Already connected to MT5")
            return
            
        print("Connecting to MT5...")
        self.state = connect_to_mt5(self.state)
        self.connected = self.state.connected
        
        if self.connected:
            print("Successfully connected to MT5")
        else:
            print("Failed to connect to MT5")
    
    def do_analyze(self, arg):
        """Analyze current market conditions"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        args = arg.split()
        if args and args[0]:
            self.state.symbol = args[0].upper()
            
        if len(args) > 1 and args[1].isdigit():
            self.state.timeframe = int(args[1])
            
        print(f"Analyzing {self.state.symbol} on M{self.state.timeframe} timeframe...")
        self.state = analyze_market(self.state)
        
        # Display the last message which contains the analysis
        if self.state.messages:
            print(self.state.messages[-1].content)
    
    def do_positions(self, arg):
        """Check current open positions"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        args = arg.split()
        if args and args[0]:
            self.state.symbol = args[0].upper()
            
        print(f"Checking positions for {self.state.symbol}...")
        self.state = check_positions(self.state)
        
        # Display the last message which contains position info
        if self.state.messages:
            print(self.state.messages[-1].content)
    
    def do_buy(self, arg):
        """Place a BUY order: buy [volume] [tp_pips] [sl_pips]"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        args = arg.split()
        volume = 0.25  # Default value
        tp_pips = 30   # Default value
        sl_pips = 20   # Default value
        
        if args and args[0]:
            try:
                volume = float(args[0])
            except ValueError:
                print("Volume must be a number")
                return
                
        if len(args) > 1:
            try:
                tp_pips = float(args[1])
            except ValueError:
                print("TP pips must be a number")
                return
                
        if len(args) > 2:
            try:
                sl_pips = float(args[2])
            except ValueError:
                print("SL pips must be a number")
                return
        
        print(f"Placing BUY order for {self.state.symbol}, volume: {volume}, TP: {tp_pips} pips, SL: {sl_pips} pips")
        result = place_order_tool.invoke({
            "symbol": self.state.symbol,
            "order_type": "BUY",
            "volume": volume,
            "use_tp_sl": True,
            "tp_pips": tp_pips,
            "sl_pips": sl_pips
        })
        
        if result["success"]:
            print(f"BUY order placed successfully. Order ID: {result['order_id']}")
            self.state.trade_count += 1
            self.state.last_action_time = time.time()
        else:
            print(f"Failed to place BUY order: {result['message']}")
    
    def do_sell(self, arg):
        """Place a SELL order: sell [volume] [tp_pips] [sl_pips]"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        args = arg.split()
        volume = 0.25  # Default value
        tp_pips = 30   # Default value
        sl_pips = 20   # Default value
        
        if args and args[0]:
            try:
                volume = float(args[0])
            except ValueError:
                print("Volume must be a number")
                return
                
        if len(args) > 1:
            try:
                tp_pips = float(args[1])
            except ValueError:
                print("TP pips must be a number")
                return
                
        if len(args) > 2:
            try:
                sl_pips = float(args[2])
            except ValueError:
                print("SL pips must be a number")
                return
        
        print(f"Placing SELL order for {self.state.symbol}, volume: {volume}, TP: {tp_pips} pips, SL: {sl_pips} pips")
        result = place_order_tool.invoke({
            "symbol": self.state.symbol,
            "order_type": "SELL",
            "volume": volume,
            "use_tp_sl": True,
            "tp_pips": tp_pips,
            "sl_pips": sl_pips
        })
        
        if result["success"]:
            print(f"SELL order placed successfully. Order ID: {result['order_id']}")
            self.state.trade_count += 1
            self.state.last_action_time = time.time()
        else:
            print(f"Failed to place SELL order: {result['message']}")
    
    def do_close(self, arg):
        """Close positions: close [buy|sell|all]"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        args = arg.split()
        position_type = None
        
        if args and args[0].upper() in ["BUY", "SELL"]:
            position_type = args[0].upper()
            
        print(f"Closing {position_type if position_type else 'ALL'} positions for {self.state.symbol}...")
        result = close_positions_tool.invoke({
            "symbol": self.state.symbol,
            "position_type": position_type
        })
        
        if result["success"]:
            print(f"Closed {result['closed_count']} positions")
        else:
            print(f"Failed to close positions: {result['message']}")
    
    def do_status(self, arg):
        """Display current system status"""
        print("\n=== MT5 Trading System Status ===")
        print(f"Connected to MT5: {'Yes' if self.connected else 'No'}")
        print(f"Trading symbol: {self.state.symbol}")
        print(f"Timeframe: M{self.state.timeframe}")
        print(f"Market state: {self.state.market_state}")
        print(f"Auto trading: {'Active' if self.auto_trading else 'Inactive'}")
        print(f"Trades executed: {self.state.trade_count}")
        print(f"Last analysis time: {datetime.fromtimestamp(self.state.last_analysis_time).strftime('%Y-%m-%d %H:%M:%S') if self.state.last_analysis_time else 'Never'}")
        print(f"Last action time: {datetime.fromtimestamp(self.state.last_action_time).strftime('%Y-%m-%d %H:%M:%S') if self.state.last_action_time else 'Never'}")
        print("===============================\n")
    
    def do_exit(self, arg):
        """Exit the CLI"""
        if self.auto_trading:
            print("Stopping auto trading...")
            self.auto_trading = False
            
        print("Exiting MT5 Trading CLI...")
        return True
    
    def do_quit(self, arg):
        """Exit the CLI"""
        return self.do_exit(arg)
        
    def do_symbol(self, arg):
        """Change the trading symbol: symbol [new_symbol]"""
        if not arg:
            print(f"Current symbol: {self.state.symbol}")
            return
            
        self.state.symbol = arg.upper()
        print(f"Symbol changed to: {self.state.symbol}")
    
    def do_timeframe(self, arg):
        """Change the trading timeframe: timeframe [minutes]"""
        if not arg:
            print(f"Current timeframe: M{self.state.timeframe}")
            return
            
        try:
            self.state.timeframe = int(arg)
            print(f"Timeframe changed to: M{self.state.timeframe}")
        except ValueError:
            print("Timeframe must be a number (minutes)")
    
    def do_auto(self, arg):
        """Start automatic trading based on EMA strategy: auto [interval_seconds]"""
        if not self.connected:
            print("Not connected to MT5. Use 'connect' command first.")
            return
            
        # Parse interval if provided
        interval = 300  # Default 5 minutes
        args = arg.split()
        if args and args[0].isdigit():
            interval = int(args[0])
            
        print(f"Starting automatic trading with {interval} seconds interval...")
        print("Press Ctrl+C to stop (or use 'stop' command)")
        
        self.auto_trading = True
        
        try:
            while self.auto_trading:
                current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                print(f"\n[{current_time}] Analyzing market...")
                
                # First, analyze the market
                self.state = analyze_market(self.state)
                if self.state.messages:
                    print(self.state.messages[-1].content)
                
                # Check existing positions
                self.state = check_positions(self.state)
                if self.state.messages:
                    print(self.state.messages[-1].content)
                
                # Make trading decisions based on market state
                if self.state.market_state == "BULLISH":
                    print(f"[{current_time}] Bullish market detected, placing BUY order")
                    self.do_buy("0.25 30 20")
                elif self.state.market_state == "BEARISH":
                    print(f"[{current_time}] Bearish market detected, placing SELL order")
                    self.do_sell("0.25 30 20")
                else:
                    print(f"[{current_time}] No clear trading signal detected (market state: {self.state.market_state})")
                
                # Wait for the next iteration
                for i in range(interval, 0, -10):
                    if not self.auto_trading:
                        break
                    print(f"Next analysis in {i} seconds...", end="\r")
                    time.sleep(10)
                    
        except KeyboardInterrupt:
            print("\nAuto trading stopped by user")
            self.auto_trading = False
    
    def do_stop(self, arg):
        """Stop automatic trading"""
        if not self.auto_trading:
            print("Auto trading is not currently active")
            return
            
        print("Stopping auto trading...")
        self.auto_trading = False
    
    def do_config(self, arg):
        """View or set configuration parameters"""
        args = arg.split()
        if not args:
            # Display current configuration
            print("\n=== Trading Configuration ===")
            print(f"Symbol: {self.state.symbol}")
            print(f"Timeframe: M{self.state.timeframe}")
            print(f"Default volume: 0.25")
            print(f"Default TP: 30 pips")
            print(f"Default SL: 20 pips")
            print("===========================\n")
            return
            
        # Set configuration parameter
        param = args[0].lower()
        if len(args) < 2:
            print(f"Please provide a value for {param}")
            return
            
        value = args[1]
        
        if param == "symbol":
            self.state.symbol = value.upper()
            print(f"Symbol set to {self.state.symbol}")
        elif param == "timeframe":
            try:
                self.state.timeframe = int(value)
                print(f"Timeframe set to M{self.state.timeframe}")
            except ValueError:
                print("Timeframe must be a number")
        else:
            print(f"Unknown parameter: {param}")
    
    def do_history(self, arg):
        """Show trading history for the current session"""
        print("\n=== Trading Session History ===")
        print(f"Total trades executed: {self.state.trade_count}")
        for i, msg in enumerate(self.state.messages):
            if "order placed successfully" in msg.content:
                print(f"{i+1}. {msg.content}")
        print("==============================\n")

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="MT5 Trading CLI")
    parser.add_argument("--symbol", type=str, help="Symbol to trade (e.g., XAUUSD)")
    parser.add_argument("--timeframe", type=int, help="Timeframe in minutes (e.g., 15 for M15)")
    parser.add_argument("--auto", action="store_true", help="Start auto trading immediately")
    parser.add_argument("--interval", type=int, default=300, help="Auto trading interval in seconds")
    return parser.parse_args()

def main():
    """Main function to start the CLI"""
    args = parse_arguments()
    
    # Initialize the CLI
    cli = MT5TradingCLI()
    
    # Set initial symbol and timeframe if provided
    if args.symbol:
        cli.state.symbol = args.symbol.upper()
        print(f"Symbol set to {cli.state.symbol}")
        
    if args.timeframe:
        cli.state.timeframe = args.timeframe
        print(f"Timeframe set to M{cli.state.timeframe}")
    
    # Connect to MT5
    cli.do_connect("")
    
    # Start auto trading if requested
    if args.auto and cli.connected:
        print(f"Auto trading requested, starting with {args.interval} seconds interval")
        # Schedule auto trading to start after CLI is running
        import threading
        threading.Timer(1.0, lambda: cli.do_auto(str(args.interval))).start()
    
    # Start the CLI
    try:
        cli.cmdloop()
    except KeyboardInterrupt:
        print("\nExiting MT5 Trading CLI...")
    finally:
        # Clean up resources if needed
        if cli.connected:
            print("Disconnecting from MT5...")
            # Ideally add a disconnect method to properly close MT5 connection
            

if __name__ == "__main__":
    main() 