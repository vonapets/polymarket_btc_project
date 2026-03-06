# Data Requirements

> **Updated Phase 2.5** — Feature priority reordered based on Phase 2 EDA ablation study.
> Exchange microstructure (order flow) was empirically demoted from PRIMARY to SUPPLEMENTARY.
> See `docs/METHODOLOGY_CHANGELOG.md` Entry 2 for full evidence.
> The current PRIMARY edge is **Volatility Structure** (GARCH std residuals, HAR-RV).

---


## Priority 0: Core Data Sources (Must-Have Before Training)

> [!CAUTION]
> **Phase 2.5 Empirical Update:** Exchange Microstructure data was originally classified
> as "PRIMARY EDGE." EDA ablation (Phase 2) showed removing all order flow features
> IMPROVED accuracy (57.7% → 58.1%). Only the top 3 order flow features are retained as
> SUPPLEMENTARY. The PRIMARY edge is now **Volatility Structure** (see Priority 1 below).

### Exchange Microstructure Data (SUPPLEMENTARY — Top 3 features only)

| Data | Source | Format | Frequency | History | Collection Method |
|------|--------|--------|-----------|---------|-------------------|
| BTC perpetual orderbook depth | Binance Futures WS | JSON → Parquet | 100ms snapshots | Collect going forward + archive.pmxt.dev for historical | `wss://fstream.binance.com/ws/btcusdt@depth20@100ms` |
| BTC spot OHLCV | Binance REST / Data Vision | CSV/Parquet | 1-minute | 2017+ | `GET /api/v3/klines` or monthly ZIP archives |
| BTC funding rate | Binance Futures REST | JSON → CSV | 8-hourly | Sept 2019+ | `GET /fapi/v1/fundingRate` |
| BTC open interest | Binance Futures REST | JSON → CSV | 5-minute | Months | `GET /futures/data/openInterestHist` |
| BTC long/short ratio | Binance Futures REST | JSON → CSV | 5m-1d | Months | `GET /futures/data/globalLongShortAccountRatio` |
| BTC taker buy/sell volume | Binance Futures REST | JSON → CSV | 5m-1d | Months | `GET /futures/data/takerlongshortRatio` |

### Polymarket Trade Data

| Data | Source | Format | History | Collection Method |
|------|--------|--------|---------|-------------------|
| Order fills (all markets) | Goldsky subgraph via poly_data | CSV (~78 GB) | 2+ years | Already in workspace (`orderFilled.csv`) |
| Processed trades | poly_data pipeline | CSV (~35 GB) | 2+ years | Already in workspace (`trades.csv`) |
| Market metadata | Gamma API via poly_data | CSV (~141 MB) | All time | Already in workspace (`markets.csv`) |
| L2 orderbook snapshots | archive.pmxt.dev | Parquet (1TB+) | Historical, ongoing | `wget -r https://archive.pmxt.dev/Polymarket/` |

### Settlement Oracle

| Data | Source | Format | Collection Method |
|------|--------|--------|-------------------|
| Chainlink BTC/USD price | Polygon contract | On-chain | Web3 RPC call to aggregator contract |

---

## Priority 1: Secondary Features (Important but Not Primary Edge)

### Volatility & Derivatives

| Data | Source | Format | Frequency | History |
|------|--------|--------|-----------|---------|
| BTC DVOL (implied vol index) | Deribit API / CryptoDataDownload | CSV | Daily | March 2021+ |
| BTC options chain | Deribit API | JSON | Snapshot | Current |

### Cross-Asset

| Data | Source | Format | Frequency | History |
|------|--------|--------|-----------|---------|
| SPY, QQQ, GLD, TLT, VIX | Yahoo Finance (`yfinance`) | CSV | Daily | Decades |
| DXY (Dollar Index) | Yahoo Finance (`DX-Y.NYB`) | CSV | Daily | Decades |

---

## Priority 2: Supplementary / Cross-Validation

| Data | Source | Size | Purpose |
|------|--------|------|---------|
| HuggingFace Polymarket dataset | `SII-WANGZJ/Polymarket_data` | 107 GB / 1.1B records | Cross-validate Goldsky data |
| Kaggle Polymarket dataset | Kaggle.com | ~200 MB | Quick EDA, market exploration |
| Dune Analytics dashboards | dune.com | SQL-queryable | Market intelligence |
| BTC on-chain metrics | CoinMetrics Community API | CSV | Supplementary signals |
| Macro events (FOMC, CPI) | Hardcoded calendars | CSV | Regime context |

---

## Data Already in Workspace

| File | Location | Size | Status |
|------|----------|------|--------|
| `orderFilled.csv` | Workspace root | ~78 GB | ✅ Ready |
| `trades.csv` | Workspace root | ~35 GB | ✅ Ready |
| `markets.csv` | Workspace root | ~141 MB | ✅ Ready |
| `btc_4h_ohlcv.csv` | `data/raw/` | ~2 MB | ✅ Ready (need 1m) |
| `btc_bracket_markets_2025.csv` | `data/raw/` | ~200 KB | ✅ Ready |
| Various Parquet files | `data/raw/` | Variable | ✅ Partial |

---

## Phase 1 Data Collection Sequence

```
1. Filter trades.csv to BTC/ETH/SOL/XRP 15-min and 1-hour markets
2. Collect BTC 1-minute OHLCV from Binance (historical + ongoing)
3. Collect BTC funding rate history (8-hourly, back to 2019)
4. Collect BTC open interest snapshots (5-minute)
5. Download archive.pmxt.dev L2 orderbook data (selective dates)
6. Set up Binance WebSocket for real-time orderbook depth
7. Document Chainlink oracle contract and settlement behavior
8. Load into DuckDB for efficient querying
```
