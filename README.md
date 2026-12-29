<img src=".github/banner.svg" width="100%" alt="Gold Trading System: From a simple crossover script to a desktop app with ML and agents.">

# Gold Trading System

My earlier gold (XAUUSD) trading project, kept to show how it grew. It holds a desktop trading app, six versions of an EMA crossover bot, Telegram alerts, and first experiments with machine learning and LLM agents.

## What is inside

| Path | What it does |
| :-- | :-- |
| `trading_app.py` | PyQt6 desktop app to connect, configure and run the bot |
| `Auto_trade.py`, `Auto_trade_v2.py` to `v6.py` | EMA crossover bot, version by version |
| `main.py` | EMA and RSI strategies that report to Telegram |
| `strategies/` | EMA, RSI and news analysis |
| `Agents/MLBot.py`, `Agents/MLAgent.py` | Random Forest signal models |
| `Agents/mt5_trading_agent.py` | LangGraph agent that trades through tools, using a local Ollama model |
| `brokers/mt5_client.py` | MetaTrader 5 connection |

```mermaid
flowchart LR
  A[MT5 prices] --> B[EMA and RSI]
  A --> C[Random Forest]
  D[News] --> E[LLM analysis]
  B --> F[Trade management]
  C --> F
  F --> G[MetaTrader 5]
  B --> H[Telegram alerts]
  E --> H
```

## Quick start

Needs Windows with a MetaTrader 5 terminal.

```bash
pip install -r requirements.txt
copy env.template .env
python trading_app.py
```

The numbered `Auto_trade` scripts keep their settings at the top of the file. Fill those in before running one.

## Status

No longer developed, and it has no verified results. The ideas continued in [multi-agent-gold-trading](https://github.com/FiloHany/multi-agent-gold-trading) and [ichimoku-gold-bots](https://github.com/FiloHany/ichimoku-gold-bots).

## Disclaimer

Research and educational code, not financial advice. Trading can lose money. Use a demo account.

---

Built by [Filopater Hany](https://github.com/FiloHany) · [LinkedIn](https://linkedin.com/in/filo-hany)
