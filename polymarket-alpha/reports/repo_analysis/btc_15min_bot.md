# Repository Analysis: btc-15min-bot (SEARCH RESULTS)

## Original Reference
- **URL:** `https://github.com/solyassa/Polymarket-trading-bot-15min-BTC`
- **Status:** ❌ Repository not found (deleted, renamed, or made private)
- **Confirmed:** GitHub returns 404

## Equivalent Repositories Found

### 1. FrondEnt/PolymarketBTC15mAssistant ⭐ MOST RELEVANT
- **URL:** https://github.com/FrondEnt/PolymarketBTC15mAssistant
- **Author:** @krajekis
- **Purpose:** Real-time console trading assistant for BTC 15-minute Up/Down markets
- **Key features:**
  - Polymarket market selection, UP/DOWN prices, and liquidity
  - **Live WebSocket Chainlink BTC/USD price feed** (same feed as Polymarket UI)
  - Fallback to on-chain Chainlink via Polygon RPC
  - Binance spot price for reference
  - Short-term TA: Heiken Ashi, RSI, MACD, VWAP, Delta 1/3m
  - Simple live prediction (LONG/SHORT %) from TA scoring
- **Relevance:** HIGH — demonstrates Chainlink as the settlement price oracle for Polymarket crypto markets

### 2. dev-protocol/polymarket-ai-trading-bot ⭐ ML COMPETITOR
- **URL:** https://github.com/dev-protocol/polymarket-ai-trading-bot
- **Language:** TypeScript
- **Purpose:** ML pipeline to predict UP token move in 5 seconds
- **Key features:**
  - Short-horizon prediction (5s window) on 15-min crypto markets
  - Uses real-time order book and spot data
  - ML model trained on combined features
  - Attempts to predict $0.01-0.02 UP price movement
- **Relevance:** HIGH — direct ML competitor to our approach, but uses much shorter prediction horizon

### 3. aulekator/Polymarket-BTC-15-Minute-Trading-Bot
- **URL:** https://github.com/aulekator/Polymarket-BTC-15-Minute-Trading-Bot
- **Purpose:** 7-phase production-grade algorithmic trading bot for 15-min BTC markets
- **Relevance:** MEDIUM — likely more sophisticated architecture but may be a template project

### 4. terausss/15min-btc-polymarket-trading-bot
- **URL:** https://github.com/terausss/15min-btc-polymarket-trading-bot
- **Purpose:** Professional arbitrage bot for 15-min BTC markets
- **Key features:** Statistics tracking, risk management, enhanced logging
- **Relevance:** MEDIUM — arbitrage-focused, not ML directional

## Key Insight: Chainlink Oracle
The FrondEnt assistant reveals that **Polymarket uses Chainlink BTC/USD price feed for settlement** of crypto 15-minute markets. This is the oracle that determines whether BTC went "Up" or "Down." This means:
- We need to track the Chainlink price feed, not just Binance
- Any discrepancy between Binance price and Chainlink settlement price creates execution risk
- The settlement oracle introduces a small lag vs. exchange spot prices
