# Data Sources Inventory

All available data sources for the Polymarket Alpha trading system.

## Polymarket Data

| Data | Source | Access Method | Historical Depth | Rate Limits | Cost | Notes |
|------|--------|---------------|------------------|-------------|------|-------|
| Market metadata | Gamma API | REST (500/batch) | All time | 15,000/10s | $0 | `markets.csv` via poly_data |
| Order fills | Goldsky subgraph | GraphQL | 2+ years | Free | $0 | `orderFilled.csv` 70+ GB raw |
| Processed trades | poly_data pipeline | Derived | 2+ years | N/A | $0 | `trades.csv` 30+ GB |
| Pre-built snapshot | S3 archive | HTTP download | Complete | None | $0 | Saves 2+ days bootstrap |
| CLOB prices | CLOB REST API | REST | Limited for resolved | 15,000/10s | $0 | Empty for most resolved markets |
| Live orderbook | CLOB WebSocket | WebSocket | Real-time only | Unlimited | $0 | L2 data, best for live trading |
| Trade feed | CLOB WebSocket | WebSocket | Real-time only | Unlimited | $0 | Real-time fill notifications |

## Binance Data

| Data | Source | Access Method | Historical Depth | Rate Limits | Cost | Notes |
|------|--------|---------------|------------------|-------------|------|-------|
| BTC/USDT OHLCV | Binance Spot API | REST `/api/v3/klines` | 2017+ | 1200/min | $0 | 1m,5m,15m,1h,4h,1d intervals |
| BTC/USDT OHLCV | Binance Data Vision | HTTP (CDN) | 2017+ | None | $0 | Monthly ZIP archives |
| Funding rate | Binance Futures | REST `/fapi/v1/fundingRate` | Sept 2019+ | 2400/min | $0 | 8-hourly intervals |
| Open interest | Binance Futures | REST `/futures/data/openInterestHist` | Months | 2400/min | $0 | May be geo-restricted |
| Long/short ratio | Binance Futures | REST `/futures/data/globalLongShortAccountRatio` | Months | 2400/min | $0 | 5m, 15m, 30m, 1h, 2h, 4h, 1d |
| Taker buy/sell vol | Binance Futures | REST `/futures/data/takerlongshortRatio` | Months | 2400/min | $0 | Net taker direction |
| Live orderbook | Binance WebSocket | WebSocket `@depth` | Real-time only | Unlimited | $0 | 100ms, 1000ms push intervals |
| Live trades | Binance WebSocket | WebSocket `@trade` | Real-time only | Unlimited | $0 | Individual trade stream |

## Cross-Asset & Macro Data

| Data | Source | Access Method | Historical Depth | Rate Limits | Cost |
|------|--------|---------------|------------------|-------------|------|
| SPY, QQQ, GLD, TLT, VIX | Yahoo Finance | `yfinance` Python | Decades | Generous | $0 |
| DXY (Dollar Index) | Yahoo Finance (`DX-Y.NYB`) | `yfinance` Python | Decades | Generous | $0 |
| FOMC dates | Federal Reserve website | Manual + hardcoded | Complete | N/A | $0 |
| CPI release dates | BLS calendar | Manual + hardcoded | 2023+ | N/A | $0 |
| BTC on-chain metrics | CoinMetrics Community | REST API | 2017+ | Free tier | $0 |
| Deribit DVOL | Deribit API / CryptoDataDownload | REST | March 2021+ | Moderate | $0 |
| Deribit options chain | Deribit API | REST | Snapshot only | Moderate | $0 |

## Data Already Collected (in workspace)

| File | Size | Description |
|------|------|-------------|
| `orderFilled.csv` | ~78 GB | Raw Goldsky order fills (workspace root) |
| `trades.csv` | ~35 GB | Processed trades (workspace root) |
| `markets.csv` | ~141 MB | Market metadata (workspace root) |
| `btc_4h_ohlcv.csv` | ~2 MB | BTC 4H candles (data/raw/) |
| `btc_bracket_markets_2025.csv` | ~200 KB | Polymarket bracket metadata |
| Various parquet files | Variable | Cross-asset, funding, DVOL, on-chain |

## Priority for Phase 1

| Priority | Data | Reason |
|----------|------|--------|
| P0 | Polymarket 15-min market trades | Core training data |
| P0 | BTC 1-minute OHLCV | Primary feature source |
| P0 | BTC orderbook snapshots | Order flow features |
| P1 | BTC funding rate + OI | Derivatives features |
| P1 | Live WebSocket streams | Execution layer |
| P2 | Cross-asset (SPY, DXY, VIX) | Regime features |
| P2 | On-chain metrics | Supplementary signals |
