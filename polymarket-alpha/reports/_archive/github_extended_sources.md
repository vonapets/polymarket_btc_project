# GitHub Extended Sources

## Additional Repositories from Deep Dive

### ML / Quantitative Projects

| # | Repository | Stars | Description | Key Insight |
|---|-----------|-------|-------------|-------------|
| 1 | **NavnoorBawa/polymarket-prediction-system** | – | ML prediction system using XGBoost, LightGBM, stacking ensembles | Closest ML competitor. Generates trading signals with confidence scores. RSI + volatility features. |
| 2 | **dev-protocol/polymarket-ai-trading-bot** | – | ML pipeline for 5-second UP token prediction | Uses real-time orderbook + spot data. Very short horizon (our 15-min is different). |
| 3 | **dev-protocol/polymarket-trading-bot** | – | TypeScript bot for binary crypto markets (15m, 60m, 240m, 1440m) | Multi-timeframe support. CLOB connection patterns. |
| 4 | **pulsemindcover/Polymarket-AI-Trading-Bot** | – | AI-powered macOS trading script | Analyzes markets, makes trade decisions, configurable risk management. |
| 5 | **FrondEnt/PolymarketBTC15mAssistant** | – | Real-time BTC 15m assistant with Chainlink feed | Reveals Chainlink as settlement oracle. TA scoring (RSI, MACD, VWAP). |

### Infrastructure & Data Projects

| # | Repository | Description | Key Insight |
|---|-----------|-------------|-------------|
| 6 | **warproxxx/poly_data** (already analyzed) | Gold-standard data pipeline | S3 snapshots, Goldsky integration |
| 7 | **warproxxx/poly-maker** (already analyzed) | MM bot (unprofitable) | Position merging, Google Sheets config |
| 8 | **franko74/polymarket-arbitrage-bot-btc-eth-15m** | Rust-based ETH/BTC 15m arb bot | Rust for speed; monitors + trades 15-min markets |
| 9 | **solzen77/polymarket-trading-bot-rust** | Rust-powered Polymarket trading bot | High-speed execution, mispriced market identification |
| 10 | **leonyx007/Polymarket-CopyTrading-Bot** | Copy trading bot | Replicates successful wallet strategies |

### Data / Research Resources

| # | Repository/Resource | Description | Key Insight |
|---|---------------------|-------------|-------------|
| 11 | **archive.pmxt.dev/Polymarket** | 1TB+ orderbook snapshots (continuously updated) | Parquet format. Granular L2 orderbook data. Free. Best backtesting data source outside poly_data. |
| 12 | **SII-WANGZJ/Polymarket_data** (HuggingFace) | 107GB, 1.1B records, 268K+ markets | On-chain trading data. Most comprehensive single dataset. |
| 13 | **Kaggle: Polymarket Prediction Markets Dataset** | Market data with orderbook fields | bestBid, bestAsk, acceptingOrders. Updated Dec 2025. |
| 14 | **Polyseer** (open-source, Reddit mentions) | AI deep-research app for prediction markets | Multi-agent system, LLMs, external search. Generates comprehensive reports per market. |

## Key Takeaways for Our Strategy

1. **No public ML directional predictor uses exchange order flow features.** NavnoorBawa uses basic RSI/volatility. dev-protocol uses 5s horizon (we use 15-min). This is our competitive advantage.
2. **Rust bots exist for speed** — we may need to consider execution speed in Phase 8+.
3. **archive.pmxt.dev is a goldmine** — 1TB+ of L2 orderbook snapshots is exactly what we need for backtesting order flow features.
4. **Copy trading is a known strategy** — we should monitor for copy traders following our trades if we go live.
