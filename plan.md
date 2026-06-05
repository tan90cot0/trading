# Crypto Mean-Reversion Trading Bot (MVP)
## Goal
Build a production-quality automated crypto trading system focused on:
- simplicity
- safety
- modularity
- realistic backtesting
- long-term iteration
The system should:
- collect live + historical market data
- backtest strategies
- paper trade
- execute real trades
- track performance
- support future strategy expansion
Initial focus:
- Binance Spot
- Low-frequency mean reversion strategy
- Tiny capital deployment
- No leverage initially
---
# Core Philosophy
This is NOT:
- an AI prediction bot
- a gambling system
- a high-frequency trading system
- an indicator spam strategy
This IS:
- a disciplined quantitative trading system
- focused on risk management
- statistical validation
- modular architecture
- reproducibility
- safety-first execution
---
# Tech Stack
## Language
- Python 3.12+
## APIs
- CCXT
- Binance REST + WebSocket APIs
## Data
- PostgreSQL + TimescaleDB
OR
- Parquet files for lightweight mode
## Libraries
- pandas
- polars
- numpy
- vectorbt
- pydantic
- fastapi
- asyncio
- websockets
- sqlalchemy
- loguru
## Infra
- Docker
- Docker Compose
## Hosting
- Ubuntu VM
---
# High-Level Architecture
System modules:
1. market_data/
2. strategy_engine/
3. backtester/
4. execution_engine/
5. risk_engine/
6. portfolio_tracker/
7. monitoring/
8. dashboard/
9. config/
10. storage/
Everything should be modular and independently replaceable.
---
# Folder Structure
```txt
project_root/
│
├── market_data/
├── strategy_engine/
├── backtester/
├── execution_engine/
├── risk_engine/
├── portfolio/
├── monitoring/
├── dashboard/
├── storage/
├── configs/
├── scripts/
├── tests/
├── docker/
├── docs/
└── main.py

⸻

PHASE 1 — Market Data System

Requirements

Build a robust market data ingestion system.

Features

* Fetch historical candles
* Subscribe to live WebSocket streams
* Support:
    * 1m
    * 5m
    * 15m
    * 1h
* Persist all data locally
* Handle reconnects automatically
* Handle rate limits
* Retry logic
* Logging

Data Fields

Store:

* timestamp
* open
* high
* low
* close
* volume

Initial Symbols

* BTCUSDT
* ETHUSDT
* SOLUSDT

Storage

Preferred:

* TimescaleDB

Fallback:

* partitioned parquet files

⸻

PHASE 2 — Backtesting Engine

Goal

Create a realistic event-driven backtesting engine.

Requirements

Include:

* trading fees
* slippage simulation
* latency assumptions
* partial fills simulation
* configurable spread

Metrics

Calculate:

* Sharpe ratio
* max drawdown
* win rate
* expectancy
* total return
* CAGR
* volatility
* profit factor

Features

* configurable date ranges
* parameter sweeps
* walk-forward testing
* out-of-sample validation

IMPORTANT

Avoid lookahead bias.

Never use future candles.

⸻

PHASE 3 — Initial Trading Strategy

Strategy Type

Mean Reversion with Volatility Filter

Core Logic

Entry Long

Enter when:

1. price deviates significantly below short-term moving average
2. volatility is elevated
3. broader trend filter is neutral or mildly bullish

Exit

Exit when:

1. price reverts toward mean
    OR
2. stop loss hit
    OR
3. max holding period exceeded

Risk Rules

* max 1–2% risk per trade
* max daily drawdown limit
* cooldown after consecutive losses
* hard stop loss mandatory

No Leverage Initially

⸻

Example Starter Strategy

This is only a baseline strategy.

Indicators

* z-score of price deviation
* ATR volatility filter
* moving average trend filter

Example Logic

Long Entry

IF:

* z-score < -2
    AND
* ATR above threshold
    AND
* price above long-term moving average

THEN:

* buy

Exit

IF:

* z-score > -0.5
    OR
* stop loss hit
    OR
* timeout reached

THEN:

* sell

All thresholds configurable.

⸻

PHASE 4 — Paper Trading

Requirements

Create paper trading environment before real deployment.

Features

* simulated fills
* live market data
* realistic fee simulation
* persistent trade history
* daily PnL tracking

Dashboard Metrics

Show:

* open positions
* realized PnL
* unrealized PnL
* win rate
* drawdown
* recent trades

⸻

PHASE 5 — Real Execution Engine

Requirements

Exchange

Binance Spot

Features

* market orders
* limit orders
* cancel orders
* order tracking
* retries
* duplicate prevention
* idempotent execution

Safety Features

MANDATORY:

* kill switch
* emergency stop
* max position size
* max daily loss
* stale data detection
* exchange disconnect handling

⸻

PHASE 6 — Monitoring & Alerts

Logging

Structured logs for:

* trades
* errors
* signals
* fills
* reconnects

Alerts

Telegram integration:

* trade opened
* trade closed
* critical failure
* drawdown threshold
* API disconnect

⸻

PHASE 7 — Dashboard

Build lightweight dashboard

Use:

* FastAPI
* simple frontend

Dashboard Features

* portfolio value
* trade history
* live signals
* PnL charts
* strategy metrics
* current positions
* logs viewer

⸻

Risk Management Rules (CRITICAL)

The bot MUST prioritize survival over returns.

Hard Rules

* never risk more than configured %
* never average down infinitely
* no martingale
* no revenge trading logic
* no hidden leverage

Global Limits

* max daily loss
* max weekly loss
* max concurrent positions

⸻

Deployment

Dockerized Deployment

Provide:

* docker-compose.yml
* environment configs
* startup scripts

Environment Variables

Store securely:

* API keys
* secrets
* config values

Never hardcode secrets.

⸻

Testing

Unit Tests

Test:

* signal generation
* risk engine
* order sizing
* PnL calculations

Integration Tests

Test:

* exchange connectivity
* WebSocket reconnects
* order lifecycle

⸻

Future Expansion Ideas

DO NOT BUILD YET.

Future modules:

* multi-strategy engine
* portfolio optimization
* cross-exchange arbitrage
* market making
* ML-based regime detection
* reinforcement learning experiments
* options trading
* sentiment analysis

Current focus:
SIMPLE + ROBUST.

⸻

IMPORTANT ENGINEERING PRINCIPLES

Priority Order

1. correctness
2. safety
3. reliability
4. observability
5. modularity
6. performance

NOT:

* fancy AI
* over-optimization
* prediction hype

⸻

Code Quality Requirements

* strongly typed
* modular
* async where appropriate
* production-quality logging
* clear abstractions
* dependency injection where useful
* minimal coupling

Avoid:

* giant files
* tightly coupled strategy logic
* hidden state
* magic constants

⸻

Deliverables

The AI coding tool should generate:

1. full project structure
2. Docker setup
3. market data pipeline
4. backtesting engine
5. initial strategy implementation
6. paper trading system
7. Binance execution integration
8. dashboard
9. monitoring + alerts
10. documentation
11. setup instructions

⸻

Final Goal

The system should:

* run 24/7 on a VM
* recover gracefully from failures
* support easy strategy experimentation
* support future scaling
* prioritize long-term survivability over short-term gains

