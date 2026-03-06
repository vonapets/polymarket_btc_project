# Repository Analysis: poly_data

## Overview
- **Purpose:** Comprehensive Polymarket data pipeline — the standard tool for historical data collection
- **Language:** Python (polars + pandas)
- **Last updated:** Active (Goldsky data continuously updated)
- **License:** "Go wild with it" (unrestricted)

## Architecture
- **Project structure:**
  - `update_all.py` — Master orchestrator (runs 3 stages sequentially)
  - `update_utils/update_markets.py` — Fetch all markets from Gamma API
  - `update_utils/update_goldsky.py` — Scrape order-filled events from Goldsky subgraph
  - `update_utils/process_live.py` — Transform raw orders into structured trades
  - `poly_utils/utils.py` — Market loading, missing token handling, platform wallets
- **Data flow:** Gamma API → `markets.csv` → Goldsky subgraph → `orderFilled.csv` → processing → `trades.csv`

## API Patterns
- **Goldsky subgraph:** GraphQL queries with pagination and timestamp-based resume
- **Gamma API:** REST, batch fetching (500/request), offset-based pagination
- **Rate limiting:** Automatic backoff on rate limits, server errors

## Data Handling
- **Outputs:**
  - `markets.csv` — All market metadata (100-200 MB)
  - `goldsky/orderFilled.csv` — Raw order fills (70+ GB)
  - `processed/trades.csv` — Structured trades (30+ GB)
- **Schema:**
  - Markets: `createdAt, id, question, answer1, answer2, neg_risk, market_slug, token1, token2, condition_id, volume, ticker, closedTime`
  - OrderFilled: `timestamp, maker, makerAssetId, makerAmountFilled, taker, takerAssetId, takerAmountFilled, transactionHash`
  - Trades: `timestamp, market_id, maker, taker, nonusdc_side, maker_direction, taker_direction, price, usd_amount, token_amount, transactionHash`

## Strategy Logic
- No trading strategy — pure data pipeline
- Includes example notebooks for trader analysis and backtesting

## Code Quality
- Clean, well-documented code
- Uses polars for high-performance data processing
- Resumable operations (idempotent)
- Missing market auto-discovery

## Lessons Learned
- **S3 pre-built snapshot available** — saves 2+ days of initial collection
- Goldsky subgraph is the authoritative on-chain data source
- Filter by `maker` column for user-specific trade analysis
- Platform wallets tracked: `0xc5d563...`, `0x4bfb41d5...`
- All amounts divided by 10^6 for normalization

## Reusable Components
- **Adapt:** Entire pipeline as our primary data source. Use S3 snapshot for bootstrap.
- **Follow:** Goldsky → process → trades pattern; incremental processing; polars usage
- **Avoid:** Nothing — this is the gold standard for Polymarket data
