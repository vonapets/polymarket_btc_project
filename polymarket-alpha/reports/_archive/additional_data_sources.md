# Additional Data Sources

## NEW Data Sources (Not in Phase 0)

### 1. archive.pmxt.dev — Polymarket Orderbook Snapshots ⭐ CRITICAL
- **URL:** https://archive.pmxt.dev/Polymarket
- **Data type:** L2 orderbook snapshots (timestamped bid/ask depth)
- **Format:** Parquet files
- **Size:** 1TB+ (continuously updated)
- **Time range:** Historical, ongoing
- **Cost:** Free
- **Collection method:** Direct HTTP download
- **Effort to integrate:** LOW — Parquet files load directly into DuckDB/pandas
- **Value:** HIGHEST — enables backtesting order flow features, liquidity analysis, spread dynamics, queue position simulation
- **Priority:** P0 — must integrate before Phase 1

### 2. SII-WANGZJ/Polymarket_data (HuggingFace) ⭐ HIGH VALUE
- **URL:** https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data
- **Data type:** On-chain trading data from Polymarket
- **Size:** 107 GB
- **Records:** 1.1 billion across 268K+ markets
- **Time range:** Historical (comprehensive)
- **Cost:** Free
- **Collection method:** HuggingFace datasets API or direct download
- **Effort to integrate:** LOW-MEDIUM — standard HF dataset format
- **Value:** HIGH — could supplement/cross-validate our Goldsky data

### 3. Kaggle: Polymarket Prediction Markets Dataset
- **URL:** https://www.kaggle.com/datasets (search "Polymarket")
- **Data type:** Market metadata with orderbook fields (bestBid, bestAsk, acceptingOrders)
- **Time range:** Historical (updated Dec 2025)
- **Cost:** Free
- **Collection method:** Kaggle API download
- **Effort to integrate:** LOW
- **Value:** MEDIUM — useful for cross-validation, smaller scope

### 4. Dune Analytics Dashboards
- **URL:** https://dune.com (search "Polymarket")
- **Data type:** On-chain activity, trades, volumes, user stats
- **Format:** SQL-queryable, exportable CSV
- **Cost:** Free tier available (limited queries)
- **Collection method:** Dune API or manual SQL queries
- **Key dashboards:**
  - Polymarket activity overview
  - CLOB market spike detection
  - Volume and user growth metrics
- **Effort to integrate:** MEDIUM — requires custom SQL queries
- **Value:** MEDIUM — good for macro-level market intelligence, not trade-level

### 5. polymarketdata.co — Execution Research Data
- **URL:** https://polymarketdata.co
- **Data type:** L2 order book snapshots with execution-accurate timestamps
- **Purpose:** Backtesting and liquidity analysis
- **Cost:** Paid (pricing unknown)
- **Effort to integrate:** LOW (if data format is standard)
- **Value:** HIGH for execution modeling — but may overlap with free archive.pmxt.dev

### 6. Chainlink BTC/USD Price Feed (On-Chain Oracle)
- **URL:** Polygon contract (Chainlink Data Feed)
- **Data type:** BTC/USD price used for Polymarket crypto market settlement
- **Access method:** Web3 RPC call to Chainlink aggregator contract on Polygon
- **Cost:** Free (RPC calls)
- **Effort to integrate:** MEDIUM — requires Web3 library and Polygon RPC
- **Value:** CRITICAL — this is the settlement oracle. Any Binance-Chainlink price divergence affects outcomes.
- **Priority:** P0 — must track in live trading system

### 7. CryptoDataDownload — Historical DVOL
- **URL:** https://www.cryptodatadownload.com
- **Data type:** Deribit DVOL index historical data, BTC/ETH options data
- **Cost:** Free
- **Collection method:** Direct CSV download
- **Format:** Standard CSV with timestamps
- **Effort to integrate:** LOW
- **Value:** MEDIUM — supplements our existing DVOL collection

## Integration Priority Matrix

| Priority | Source | Phase | Reason |
|----------|--------|-------|--------|
| P0 | archive.pmxt.dev | Phase 1 | Best orderbook data for backtesting |
| P0 | Chainlink feed | Phase 7 (execution) | Settlement oracle |
| P1 | HuggingFace dataset | Phase 1 | Cross-validation of trade data |
| P2 | Dune Analytics | Phase 2 (EDA) | Market intelligence |
| P2 | Kaggle dataset | Phase 2 (EDA) | Quick exploration |
| P3 | polymarketdata.co | Phase 6 (execution) | If free data insufficient |
| P3 | CryptoDataDownload | Phase 1 | DVOL gap-filling |
