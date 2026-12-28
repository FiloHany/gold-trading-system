# mt5_trading_agent.py
from typing import List, Dict, Any, Literal, Optional, TypedDict, Union
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from mt5_trading_tool import (
    mt5_tools, connect_mt5_tool, get_market_data_tool, 
    place_order_tool, close_positions_tool, get_positions_tool
)

from langchain_ollama import ChatOllama  # Changed to ChatOllama instead of OllamaLLM
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
import time
import logging

# Set up logging
logging.basicConfig(
    filename=f'mt5_agent_{time.strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Configure ChatOllama with proper settings for Llama 3.2
model = ChatOllama(
    model="llama3.2",
    temperature=0,
    format="json",  # This helps with tool outputs
   # base_url="http://localhost:11434/api/chat"  # Make sure this points to your Ollama server
)

# Define agent state
class TradingState(BaseModel):
    """State for the trading agent"""
    connected: bool = Field(default=False, description="Whether connected to MT5")
    symbol: str = Field(default="XAUUSD", description="Symbol to trade")
    timeframe: int = Field(default=15, description="Timeframe in minutes")
    market_state: str = Field(default="UNKNOWN", description="Current market state")
    active_strategy: str = Field(default="NONE", description="Active trading strategy")
    last_analysis_time: float = Field(default=0, description="Timestamp of last analysis")
    trade_count: int = Field(default=0, description="Number of trades executed")
    consecutive_losses: int = Field(default=0, description="Consecutive losing trades")
    last_action_time: float = Field(default=0, description="Timestamp of last trade action")
    messages: List[Union[HumanMessage, AIMessage]] = Field(
        default_factory=list, description="Conversation messages"
    )
    current_market_data: Dict[str, Any] = Field(
        default_factory=dict, description="Current market data including indicators"
    )
    strategy_results: Dict[str, bool] = Field(
        default_factory=dict, description="Results of strategy evaluations"
    )

    # Add Config class with arbitrary_types_allowed=True to handle custom types
    class Config:
        arbitrary_types_allowed = True

# Define state transitions
def connect_to_mt5(state: TradingState) -> TradingState:
    """Connect to MT5 platform"""
    # In a real implementation, these would be securely stored or passed as parameters
    login = 0
    password = "REDACTED"
    server = "MetaQuotes-Demo"
    
    logging.info(f"Attempting to connect to MT5: {server}")
    
    try:
        # Pass a single dictionary as input
        result = connect_mt5_tool.invoke({"login": login, "password": password, "server": server})
        
        logging.info(f"MT5 connection result: {result['success']}")
        # Fix: Use model_dump() instead of dict()
        return TradingState(
            **{**state.model_dump(), 
               "connected": result["success"],
               "messages": state.messages + [
                   AIMessage(content=f"MT5 Connection: {result['message']}")
               ]
            }
        )
    except Exception as e:
        logging.error(f"Error connecting to MT5: {str(e)}")
        # Fix: Use model_dump() instead of dict()
        return TradingState(
            **{**state.model_dump(),
               "connected": False,
               "messages": state.messages + [
                   AIMessage(content=f"MT5 Connection failed: {str(e)}")
               ]
            }
        )

def analyze_market(state: TradingState) -> TradingState:
    """Analyze market conditions"""
    if not state.connected:
        logging.warning("Cannot analyze market: Not connected to MT5")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content="Cannot analyze market: Not connected to MT5")
               ]
            }
        )
    
    logging.info(f"Analyzing market for {state.symbol} on M{state.timeframe}")
    result = get_market_data_tool.invoke({
        "symbol": state.symbol,
        "timeframe": state.timeframe,
        "bars": 300
    })
    
    if not result["success"]:
        logging.error(f"Market analysis failed: {result['message']}")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=f"Market analysis failed: {result['message']}")
               ]
            }
        )
    
    market_state = result["analysis"]["market_state"]
    logging.info(f"Market state determined: {market_state}")
    
    message = f"Market Analysis for {state.symbol}:\n"
    message += f"- Long-term trend: {result['analysis']['long_term_trend']}\n"
    message += f"- Short-term trend: {result['analysis']['short_term_trend']}\n"
    message += f"- Market state: {market_state}\n"
    message += f"- EMAs: 5={result['data']['ema_5']:.2f}, 8={result['data']['ema_8']:.2f}, "
    message += f"13={result['data']['ema_13']:.2f}, 50={result['data']['ema_50']:.2f}, 200={result['data']['ema_200']:.2f}\n"
    
    if result["analysis"]["potential_crossover"]:
        message += "- Potential EMA crossover detected - proceed with caution\n"
    if result["analysis"]["is_choppy"]:
        message += "- Choppy market conditions detected - consider reducing position size\n"
    
    # Store the market data for strategy evaluation
    current_market_data = {
        "close": result['data']['close'],
        "open": result['data']['open'],
        "high": result['data']['high'],
        "low": result['data']['low'],
        "volume": result['data']['volume'],
        "ema_5": result['data']['ema_5'],
        "ema_8": result['data']['ema_8'],
        "ema_13": result['data']['ema_13'],
        "ema_50": result['data']['ema_50'],
        "ema_200": result['data']['ema_200'],
        "is_choppy": result["analysis"]["is_choppy"],
        "potential_crossover": result["analysis"]["potential_crossover"],
        "long_term_trend": result["analysis"]["long_term_trend"],
        "short_term_trend": result["analysis"]["short_term_trend"],
        "market_state": market_state
    }
    
    # Evaluate all strategies
    strategy_results = evaluate_strategies(current_market_data)
    
    return TradingState(
        **{**state.model_dump(),
           "market_state": market_state,
           "last_analysis_time": time.time(),
           "current_market_data": current_market_data,
           "strategy_results": strategy_results,
           "messages": state.messages + [
               AIMessage(content=message)
           ]
        }
    )

def evaluate_strategies(market_data: Dict[str, Any]) -> Dict[str, bool]:
    """Evaluate all trading strategies and return results"""
    results = {}
    
    # Strategy 1: EMA Cross Strategy
    ema_cross_buy = (
        market_data["ema_5"] > market_data["ema_8"] > market_data["ema_13"] and
        market_data["long_term_trend"] == "BULLISH"
    )
    logging.info(f"EMA Cross Buy Signal: {ema_cross_buy}")
    results["ema_cross_buy"] = ema_cross_buy
    
    ema_cross_sell = (
        market_data["ema_13"] > market_data["ema_8"] > market_data["ema_5"] and
        market_data["long_term_trend"] == "BEARISH"
    )
    logging.info(f"EMA Cross Sell Signal: {ema_cross_sell}")
    results["ema_cross_sell"] = ema_cross_sell
    
    # Strategy 2: Bollinger Band Bounce (simulated using EMA values)
    bb_distance = abs(market_data["close"] - market_data["ema_50"]) / market_data["ema_50"] * 100
    bb_bounce_buy = (
        market_data["close"] < market_data["ema_50"] * 0.997 and  # Close below lower band
        market_data["long_term_trend"] == "BULLISH" and
        not market_data["is_choppy"]
    )
    logging.info(f"BB Bounce Buy Signal: {bb_bounce_buy}")
    results["bb_bounce_buy"] = bb_bounce_buy
    
    bb_bounce_sell = (
        market_data["close"] > market_data["ema_50"] * 1.003 and  # Close above upper band
        market_data["long_term_trend"] == "BEARISH" and
        not market_data["is_choppy"]
    )
    logging.info(f"BB Bounce Sell Signal: {bb_bounce_sell}")
    results["bb_bounce_sell"] = bb_bounce_sell
    
    # Strategy 3: Trend Following with EMA 50/200 
    trend_following_buy = (
        market_data["ema_50"] > market_data["ema_200"] and
        market_data["close"] > market_data["ema_50"] and
        market_data["short_term_trend"] == "BULLISH"
    )
    logging.info(f"Trend Following Buy Signal: {trend_following_buy}")
    results["trend_following_buy"] = trend_following_buy
    
    trend_following_sell = (
        market_data["ema_200"] > market_data["ema_50"] and
        market_data["close"] < market_data["ema_50"] and
        market_data["short_term_trend"] == "BEARISH"
    )
    logging.info(f"Trend Following Sell Signal: {trend_following_sell}")
    results["trend_following_sell"] = trend_following_sell
    
    # Aggregate signals
    buy_signals = sum([
        results["ema_cross_buy"],
        results["bb_bounce_buy"],
        results["trend_following_buy"]
    ])
    sell_signals = sum([
        results["ema_cross_sell"],
        results["bb_bounce_sell"],
        results["trend_following_sell"]
    ])
    logging.info(f"Total Buy Signals: {buy_signals}")
    logging.info(f"Total Sell Signals: {sell_signals}")
    
    results["strong_buy"] = buy_signals >= 2 and market_data["market_state"] == "BULLISH"
    results["strong_sell"] = sell_signals >= 2 and market_data["market_state"] == "BEARISH"
    logging.info(f"Strong Buy Signal: {results['strong_buy']}")
    logging.info(f"Strong Sell Signal: {results['strong_sell']}")
    
    return results

def check_open_position_count(state: TradingState) -> int:
    """Check how many positions are currently open"""
    if not state.connected:
        logging.warning("Cannot check positions: Not connected to MT5")
        return 0
    
    result = get_positions_tool.invoke({"symbol": state.symbol})
    
    if not result["success"]:
        logging.error(f"Failed to get positions: {result['message']}")
        return 0
    
    return len(result["positions"])

def strategy_condition(state: TradingState) -> Literal["analyze_market", "check_positions", "trade_decision", "end"]:
    """Determine the next action after market analysis."""
    if not state.connected:
        logging.warning("Not connected to MT5, ending workflow")
        return "end"
    if state.market_state == "UNKNOWN":
        logging.info("Market state unknown, performing analysis")
        return "analyze_market"
    if state.market_state == "OCCASIONAL":
        logging.info("Occasional market detected, checking positions only")
        return "check_positions"
    logging.info(f"Clear trend detected ({state.market_state}), making trade decision")
    return "trade_decision"

def trade_condition(state: TradingState) -> Literal["check_positions", "place_buy_order", "place_sell_order", "end"]:
    """Determine the next action for trading decisions."""
    if not state.connected:
        logging.warning("Cannot make trade decisions: Not connected to MT5")
        return "end"
    
    # Check the number of open positions first
    open_positions = check_open_position_count(state)
    if open_positions >= 4:
        logging.info(f"Trade limit reached: {open_positions} positions already open")
        return "check_positions"
    
    if state.market_state not in ["BULLISH", "BEARISH"]:
        logging.info(f"Market state {state.market_state} not suitable for new trades")
        return "check_positions"
    
    current_time = time.time()
    if current_time - state.last_action_time < 300:  # 5-minute throttle
        logging.info("Trade throttled: Too soon since last action")
        return "check_positions"
    
    # Use strategy results to make decisions
    if state.strategy_results.get("strong_buy", False):
        logging.info("Strong BUY signal from multiple strategies detected")
        return "place_buy_order"
    elif state.strategy_results.get("strong_sell", False):
        logging.info("Strong SELL signal from multiple strategies detected")
        return "place_sell_order"
    
    return "check_positions"

def determine_strategy(state: TradingState) -> str:  # Changed return type to str
    """Determine trading strategy based on market state"""
    if not state.connected:
        logging.warning("Not connected to MT5, cannot determine strategy")
        return "end"  # Return string directly
    
    if state.market_state == "UNKNOWN":
        logging.info("Market state unknown, performing analysis")
        return "analyze_market"  # Return string directly
    
    if state.market_state == "OCCASIONAL":
        # In choppy/transition markets, avoid new trades
        logging.info("Occasional market detected, checking positions only")
        return "check_positions"  # Return string directly
    
    # For clear trends, proceed to trade decision
    logging.info(f"Clear trend detected ({state.market_state}), making trade decision")
    return "trade_decision"  # Return string directly

def check_positions(state: TradingState) -> TradingState:
    """Check and manage existing positions"""
    if not state.connected:
        logging.warning("Cannot check positions: Not connected to MT5")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content="Cannot check positions: Not connected to MT5")
               ]
            }
        )
    
    logging.info(f"Checking positions for {state.symbol}")
    result = get_positions_tool.invoke({"symbol": state.symbol})
    
    if not result["success"]:
        logging.error(f"Failed to get positions: {result['message']}")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=f"Failed to check positions: {result['message']}")
               ]
            }
        )
    
    if not result["positions"]:
        message = f"No open positions for {state.symbol}"
        logging.info(message)
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )
    
    # Analyze current positions
    buy_positions = [p for p in result["positions"] if p["type"] == "BUY"]
    sell_positions = [p for p in result["positions"] if p["type"] == "SELL"]
    
    message = f"Open positions for {state.symbol}:\n"
    message += f"- {len(buy_positions)} BUY positions\n"
    message += f"- {len(sell_positions)} SELL positions\n\n"
    
    total_profit = sum(p["profit"] for p in result["positions"])
    message += f"Total profit/loss: {total_profit:.2f}\n"
    
    # Check if positions need to be closed based on market state
    close_positions = False
    positions_to_close = None
    close_reason = ""
    
    # Manage positions based on market state
    if state.market_state == "BULLISH" and sell_positions:
        close_positions = True
        positions_to_close = "SELL"
        close_reason = "bearish positions in bullish market"
    elif state.market_state == "BEARISH" and buy_positions:
        close_positions = True
        positions_to_close = "BUY"
        close_reason = "bullish positions in bearish market"
    
    # Close positions if needed
    if close_positions and positions_to_close:
        logging.info(f"Closing {positions_to_close} positions due to {close_reason}")
        close_result = close_positions_tool.invoke({
            "symbol": state.symbol,
            "position_type": positions_to_close
        })
        
        message += f"\nClosed {close_result['closed_count']} {positions_to_close} positions due to {close_reason}.\n"
        logging.info(f"Closed {close_result['closed_count']} {positions_to_close} positions")
    
    return TradingState(
        **{**state.model_dump(),
           "last_action_time": time.time(),
           "messages": state.messages + [
               AIMessage(content=message)
           ]
        }
    )

def trade_decision(state: TradingState) -> str:  # Changed return type to str
    """Make trading decisions based on market analysis"""
    if not state.connected:
        logging.warning("Cannot make trade decisions: Not connected to MT5")
        return "end"  # Return string directly
    
    # Check if we have too many open positions first
    open_positions = check_open_position_count(state)
    if open_positions >= 4:
        logging.info(f"Trade limit reached: {open_positions} positions already open")
        return "check_positions"  # Return string directly
    
    # Check if we're in a well-defined trend
    if state.market_state not in ["BULLISH", "BEARISH"]:
        logging.info(f"Market state {state.market_state} not suitable for new trades")
        return "check_positions"  # Return string directly
    
    # Check if it's time to place a new trade (throttle trading frequency)
    current_time = time.time()
    if current_time - state.last_action_time < 300:  # 5 minutes throttle
        logging.info("Trade throttled: Too soon since last action")
        return "check_positions"  # Return string directly
    
    # Based on strategy results, decide trade direction
    if state.strategy_results.get("strong_buy", False):
        logging.info("Strong BUY signal from multiple strategies detected")
        return "place_buy_order"  # Return string directly
    elif state.strategy_results.get("strong_sell", False):
        logging.info("Strong SELL signal from multiple strategies detected")
        return "place_sell_order"  # Return string directly
    
    # Default to checking positions if no clear direction from strategies
    logging.info("No strong signals from strategies")
    return "check_positions"  # Return string directly

def place_buy_order(state: TradingState) -> TradingState:
    """Place a BUY order with TP/SL"""
    if not state.connected:
        logging.warning("Cannot place buy order: Not connected to MT5")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content="Cannot place buy order: Not connected to MT5")
               ]
            }
        )
    
    # Check the number of open positions first
    open_positions = check_open_position_count(state)
    if open_positions >= 4:
        message = "Cannot place BUY order: Maximum positions limit reached (4)"
        logging.warning(message)
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )
    
    logging.info(f"Placing BUY order for {state.symbol}")
    result = place_order_tool.invoke({
        "symbol": state.symbol,
        "order_type": "BUY",
        "volume": 0.25,
        "use_tp_sl": True,
        "tp_pips": 30,
        "sl_pips": 20
    })
    
    if result["success"]:
        message = f"BUY order placed successfully. Order ID: {result['order_id']}"
        logging.info(message)
        return TradingState(
            **{**state.model_dump(),
               "trade_count": state.trade_count + 1,
               "last_action_time": time.time(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )
    else:
        message = f"Failed to place BUY order: {result['message']}"
        logging.error(message)
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )

def place_sell_order(state: TradingState) -> TradingState:
    """Place a SELL order with TP/SL"""
    if not state.connected:
        logging.warning("Cannot place sell order: Not connected to MT5")
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content="Cannot place sell order: Not connected to MT5")
               ]
            }
        )
    
    # Check the number of open positions first
    open_positions = check_open_position_count(state)
    if open_positions >= 4:
        message = "Cannot place SELL order: Maximum positions limit reached (4)"
        logging.warning(message)
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )
    
    logging.info(f"Placing SELL order for {state.symbol}")
    result = place_order_tool.invoke({
        "symbol": state.symbol,
        "order_type": "SELL",
        "volume": 0.25,
        "use_tp_sl": True,
        "tp_pips": 30,
        "sl_pips": 20
    })
    
    if result["success"]:
        message = f"SELL order placed successfully. Order ID: {result['order_id']}"
        logging.info(message)
        return TradingState(
            **{**state.model_dump(),
               "trade_count": state.trade_count + 1,
               "last_action_time": time.time(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )
    else:
        message = f"Failed to place SELL order: {result['message']}"
        logging.error(message)
        return TradingState(
            **{**state.model_dump(),
               "messages": state.messages + [
                   AIMessage(content=message)
               ]
            }
        )

def receive_human_message(state: TradingState, message: HumanMessage) -> TradingState:
    """Process a message from a human operator"""
    logging.info(f"Received human message: {message.content}")
    
    # Add the human message to the conversation
    return TradingState(
        **{**state.model_dump(),
           "messages": state.messages + [message]
        }
    )

def determine_next_step(state: TradingState) -> Dict[str, Any]:
    """Determine the next step in the workflow based on current state"""
    # If not connected, first step is to connect
    if not state.connected:
        logging.info("Not connected to MT5, connecting first")
        return {"next": "connect_to_mt5"}
    
    # If market state is unknown or analysis is stale (older than 5 minutes), analyze market
    current_time = time.time()
    if state.market_state == "UNKNOWN" or current_time - state.last_analysis_time > 300:
        logging.info("Market analysis needed")
        return {"next": "analyze_market"}
    
    # Otherwise, determine trading strategy based on market state
    logging.info(f"Determining strategy for market state: {state.market_state}")
    return {"next": "determine_strategy"}

def agent_response(state: TradingState) -> TradingState:
    """Generate a response using the agent"""
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")
    open_positions = check_open_position_count(state)
    
    # Include all strategy results in the summary
    strategy_summary = "\nStrategy Evaluation:\n"
    for strategy, result in state.strategy_results.items():
        strategy_name = strategy.replace('_', ' ').title()
        strategy_summary += f"- {strategy_name}: {'Yes' if result else 'No'}\n"
    
    prompt = f"""
You are a professional trading assistant. Based on the following trading system status, provide a structured JSON response containing two fields: 'assessment' (a concise analysis of the current market situation) and 'recommendation' (suggested action: 'buy', 'sell', 'hold', or 'wait').

Current trading system status as of {current_time}:
- Connected to MT5: {'Yes' if state.connected else 'No'}
- Trading symbol: {state.symbol}
- Market state: {state.market_state}
- Timeframe: M{state.timeframe}
- Trades executed total: {state.trade_count}
- Current open positions: {open_positions}/4
{strategy_summary}

Please provide your response in the following JSON format:
{{
    "assessment": "Your analysis of the current market situation",
    "recommendation": "Your suggested action: 'buy', 'sell', 'hold', or 'wait'"
}}

Ensure the 'assessment' provides a brief, professional analysis, and the 'recommendation' is one of the specified actions. If signals are unclear or insufficient, base your recommendation on the available data and market state.
"""
    
    try:
        response = model.invoke(prompt)
        agent_message = response.content
        
        # Parse and validate JSON response
        import json
        try:
            json_response = json.loads(agent_message)
            if "assessment" in json_response and "recommendation" in json_response:
                formatted_message = f"Assessment: {json_response['assessment']}\nRecommendation: {json_response['recommendation']}"
                logging.info(f"Agent response: {formatted_message}")
            else:
                formatted_message = "Error: Agent response missing required fields 'assessment' or 'recommendation'"
                logging.warning(formatted_message)
        except json.JSONDecodeError:
            formatted_message = "Error: Agent response is not valid JSON"
            logging.warning(f"{formatted_message} - Received: {agent_message}")
    except Exception as e:
        formatted_message = f"Error generating response: {str(e)}"
        logging.error(formatted_message)
    
    # Ensure a response is always added to the state
    return TradingState(
        **{**state.model_dump(),
           "messages": state.messages + [
               AIMessage(content=formatted_message)
           ]
        }
    )

def main():
    """Create and run the trading agent workflow"""
    # Create the graph
    workflow = StateGraph(TradingState)
    
    # Add nodes
    workflow.add_node("connect_to_mt5", connect_to_mt5)
    workflow.add_node("analyze_market", analyze_market)
    workflow.add_node("check_positions", check_positions)
    workflow.add_node("trade_decision", lambda state: state)  # Pass-through node
    workflow.add_node("place_buy_order", place_buy_order)
    workflow.add_node("place_sell_order", place_sell_order)
    workflow.add_node("agent_response", agent_response)
    
    # Add edges
    workflow.add_edge("connect_to_mt5", "analyze_market")
    
    # Conditional edges after analyze_market
    workflow.add_conditional_edges(
        "analyze_market",
        strategy_condition,
        {
            "analyze_market": "analyze_market",
            "check_positions": "check_positions",
            "trade_decision": "trade_decision",
            "end": END
        }
    )
    
    # Conditional edges after trade_decision
    workflow.add_conditional_edges(
        "trade_decision",
        trade_condition,
        {
            "check_positions": "check_positions",
            "place_buy_order": "place_buy_order",
            "place_sell_order": "place_sell_order",
            "end": END
        }
    )
    
    # After placing orders, go to check_positions
    workflow.add_edge("place_buy_order", "check_positions")
    workflow.add_edge("place_sell_order", "check_positions")
    
    # After check_positions, go to agent_response
    workflow.add_edge("check_positions", "agent_response")
    
    # After agent_response, end
    workflow.add_edge("agent_response", END)
    
    # Set the entry point
    workflow.set_entry_point("connect_to_mt5")
    
    # Compile the graph
    compiled_workflow = workflow.compile()
    
    # Run the workflow
    try:
        config = {"recursion_limit": 100}  # Prevent infinite loops
        for event in compiled_workflow.stream(TradingState(), config=config):
            if isinstance(event, dict):
                node_name = list(event.keys())[0] if event else "unknown"
                logging.info(f"Completed node: {node_name}")
                if node_name == "__end__":
                    logging.info("Workflow completed")
                    break
        logging.info("Trading agent completed execution")
    except Exception as e:
        logging.critical(f"Error in workflow execution: {str(e)}")
        import traceback
        logging.critical(traceback.format_exc())

def run_trading_loop():
    """Run the trading loop indefinitely with restart capability"""
    while True:
        try:
            logging.info("Starting MT5 trading agent")
            main()
            # Sleep between runs to prevent rapid restarts in case of errors
            time.sleep(60)
        except KeyboardInterrupt:
            logging.info("Trading agent stopped by user")
            break
        except Exception as e:
            logging.critical(f"Critical error in trading loop: {str(e)}")
            logging.info("Restarting trading agent after error")
            time.sleep(300)  # Wait 5 minutes before restart

if __name__ == "__main__":
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)
    run_trading_loop()



    