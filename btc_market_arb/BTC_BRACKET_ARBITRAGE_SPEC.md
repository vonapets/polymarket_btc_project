# BTC Bracket Arbitrage: Distributional Forecasting for Polymarket Price Brackets

## Research Objective

This project implements a **conditional density estimation** framework for pricing 
Bitcoin daily bracket markets on Polymarket. The core scientific question:

> *Can we construct a probability distribution P̂(S_T ∈ [L_i, U_i] | ℱ_t) that 
> systematically outprices the Polymarket crowd, generating positive expected value 
> after transaction costs?*

Where:
- S_T = BTC/USDT price at resolution time (Binance 1m candle at 12:00 PM ET)
- [L_i, U_i] = bracket boundaries (e.g., [$93k, $95k])
- ℱ_t = information set at time t (OHLCV, options, on-chain, cross-asset)

## Theoretical Foundation

### Bracket Pricing as Digital Range Options

Each Polymarket bracket is economically equivalent to a **digital range option** 
(or butterfly spread in the continuous limit). The fair value is:

```
V_bracket(i) = e^{-rτ} · P^Q(S_T ∈ [L_i, U_i])
```

Where P^Q denotes the risk-neutral probability measure. Since Polymarket settles 
at $1.00 for the winning bracket and r ≈ 0 for 1-7 day horizons, the fair price 
is simply P^Q(S_T ∈ [L_i, U_i]).

### Three Approaches to Bracket Fair Value

1. **Breeden-Litzenberger (1978)**: Extract risk-neutral density from Deribit BTC 
   options via the second derivative of call prices with respect to strike:
   
   ```
   f^Q(K) = e^{rτ} · ∂²C/∂K² |_{K}
   ```
   
   Integrate over bracket bounds: P(S_T ∈ [L,U]) = ∫_L^U f^Q(K) dK

2. **Parametric Conditional Density**: Forecast distribution parameters (μ, σ, ν, ξ) 
   conditional on features, assuming Student-t, NIG, or mixture distribution for 
   log-returns. Compute bracket probabilities analytically.

3. **Quantile Regression Forest/LightGBM**: Non-parametric approach estimating 
   conditional quantiles τ ∈ {0.01, 0.025, ..., 0.975, 0.99}, interpolating to 
   reconstruct CDF, then integrating over brackets.

### Simulating Historical Bracket Prices (Pre-2025)

Since Polymarket BTC bracket markets only began in late February 2025, historical 
backtesting requires synthetic bracket price generation. We implement three methods:

**Method A — Deribit-Implied Fair Values (Gold Standard)**
- Use historical Deribit BTC options (available since ~2019) to extract the 
  risk-neutral density via Breeden-Litzenberger
- Integrate over hypothetical bracket boundaries to get "fair" prices
- Add calibrated noise from 2025 Polymarket data (bid-ask spread model, 
  behavioral deviation model)

**Method B — Parametric Fair Values (Extended History)**
- Use GARCH/HAR-RV volatility forecasts to parameterize conditional distributions
- Apply Black-Scholes with time-varying volatility, or Student-t returns
- Available wherever BTC OHLCV data exists (2013+)

**Method C — Empirical Calibration from 2025 Data**
- Estimate the mapping: P_market = g(P_fair, TTL, liquidity, distance_from_spot)
- Apply to historical fair values to generate realistic "market prices"
- Captures systematic mispricing patterns (e.g., center-bracket overpricing)

## Data Architecture

### Required Datasets

| Dataset | Source | Frequency | History | Purpose |
|---------|--------|-----------|---------|---------|
| BTC/USDT OHLCV | Binance API | 1m, 5m, 15m, 1h, 4h, 1d | 2017-present | Realized volatility, intraday patterns |
| BTC/USDT Trades | Binance API | tick-level | 2020-present | Jump detection (BPV) |
| Deribit BTC DVOL | CryptoDataDownload | daily | 2021-present | Implied volatility benchmark |
| Deribit BTC Options | Deribit API/Tardis | daily snapshots | 2019-present | Risk-neutral density (Breeden-Litzenberger) |
| Polymarket Brackets | Polymarket Gamma API | market metadata | Feb 2025-present | Bracket structure, resolution |
| Polymarket Order Fills | Goldsky subgraph | tick-level | Nov 2022-present | Historical trade prices |
| SPY, DXY, GLD, TLT, VIX | Yahoo Finance | daily | 2017-present | Cross-asset correlations |
| ETH/USDT OHLCV | Binance API | 4h, 1d | 2017-present | Crypto cross-asset |
| BTC Funding Rates | Binance API | 8h | 2019-present | Leverage/sentiment |
| BTC Open Interest | Binance API | daily | 2020-present | Positioning |
| On-Chain Metrics | CoinMetrics | daily | 2010-present | Network activity |
| FOMC/CPI Dates | FRED API | event dates | 2017-present | Macro catalysts |

### Data You Need to Move

Place existing project data into the new structure:

```
btc_4h_ohlcv.csv           →  data/raw/binance/btc_4h_ohlcv.csv
coinmetrics_btc_network_data.csv  →  data/raw/onchain/coinmetrics_btc_network_data.csv
deribit_dvol_btc.csv        →  data/raw/deribit/deribit_dvol_btc.csv
btc_bracket_markets_2025.csv →  data/raw/polymarket/btc_bracket_markets_2025.csv
orderFilled.csv (Goldsky)   →  data/raw/polymarket/orderFilled.csv
```

## Project Structure

```
btc_bracket_arb/
├── README.md
├── requirements.txt
├── config.yaml                         # All parameters in one place
│
├── data/
│   ├── raw/                            # Immutable raw downloads
│   │   ├── binance/                    # BTC OHLCV (multiple timeframes)
│   │   ├── deribit/                    # DVOL + options snapshots
│   │   ├── polymarket/                 # Bracket markets + Goldsky fills
│   │   ├── cross_asset/               # SPY, DXY, GLD, TLT, VIX, ETH
│   │   ├── onchain/                   # CoinMetrics data
│   │   └── macro/                     # FOMC/CPI event calendar
│   ├── processed/                      # Cleaned, aligned datasets
│   └── features/                       # Engineered feature matrices
│
├── src/
│   ├── data_collection/               # Download & ingest scripts
│   │   ├── __init__.py
│   │   ├── binance_ohlcv.py           # Multi-timeframe BTC/ETH data
│   │   ├── binance_funding.py         # Perpetual funding rates + OI
│   │   ├── deribit_data.py            # DVOL + options chain snapshots
│   │   ├── polymarket_brackets.py     # Bracket market metadata
│   │   ├── polymarket_trades.py       # Process Goldsky orderFilled → trades
│   │   ├── polymarket_prices.py       # CLOB API price history
│   │   ├── cross_asset_data.py        # Yahoo Finance traditional markets
│   │   ├── onchain_data.py            # CoinMetrics API
│   │   ├── macro_events.py            # FOMC/CPI calendar from FRED
│   │   └── collect_all.py             # Master orchestrator
│   │
│   ├── data_processing/               # Cleaning & alignment
│   │   ├── __init__.py
│   │   ├── temporal_alignment.py      # Cross-source timestamp alignment
│   │   ├── realized_measures.py       # RV, BPV, semivariance, jumps, HAR
│   │   ├── feature_engineering.py     # Full feature construction pipeline
│   │   └── process_all.py            # Master processing orchestrator
│   │
│   ├── bracket_pricing/               # Fair value computation
│   │   ├── __init__.py
│   │   ├── risk_neutral_density.py    # Breeden-Litzenberger from options
│   │   ├── parametric_density.py      # Student-t, NIG, mixture models
│   │   ├── market_microstructure.py   # Bid-ask, behavioral deviation model
│   │   ├── synthetic_brackets.py      # Generate historical bracket structure
│   │   └── bracket_fair_value.py      # Integrate density → bracket prices
│   │
│   ├── models/                        # Predictive density models
│   │   ├── __init__.py
│   │   ├── har_rv.py                  # HAR-RV, HAR-RSV, HAR-SJ baselines
│   │   ├── lgbm_quantile.py           # LightGBM quantile regression
│   │   ├── conditional_parametric.py  # ML-predicted distribution params
│   │   └── density_ensemble.py        # CRPS-weighted model combination
│   │
│   ├── backtesting/                   # Strategy evaluation
│   │   ├── __init__.py
│   │   ├── walk_forward.py            # Expanding-window WF validation
│   │   ├── bracket_strategy.py        # Edge-based trading logic
│   │   ├── execution_model.py         # Realistic costs & slippage
│   │   └── statistical_tests.py       # DM, MCS, bootstrap, calibration
│   │
│   └── visualization/                 # Publication-quality plots
│       ├── __init__.py
│       └── plots.py
│
├── notebooks/                         # Jupyter exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_bracket_market_analysis.ipynb
│   ├── 03_density_estimation.ipynb
│   └── 04_backtest_evaluation.ipynb
│
└── scripts/                           # CLI entry points
    ├── run_collection.py
    ├── run_processing.py
    ├── run_models.py
    └── run_backtest.py
```

## Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| CRPS | < unconditional baseline | Continuous Ranked Probability Score |
| Brier Score | < 0.20 per bracket | MSE of P̂ vs binary outcome |
| Log Score | > -2.0 | -log(P̂(realized bracket)) |
| Calibration | 45° line | PIT histogram uniformity |
| Sharpe (post-cost) | > 2.0 | Annualized risk-adjusted return |
| Max Drawdown | < 20% | Worst peak-to-trough |
| Win Rate × Payoff | > 1.0 | Positive expected value |

## References

- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. 
  *Journal of Financial Econometrics*, 7(2), 174-196.
- Breeden, D.T. & Litzenberger, R.H. (1978). Prices of State-Contingent Claims 
  Implicit in Option Prices. *Journal of Business*, 51(4), 621-651.
- Barndorff-Nielsen, O.E. & Shephard, N. (2004). Power and Bipower Variation with 
  Stochastic Volatility and Jumps. *Journal of Financial Econometrics*, 2(1), 1-37.
- Patton, A.J. & Sheppard, K. (2015). Good Volatility, Bad Volatility: Signed 
  Jumps and the Persistence of Volatility. *Review of Economics and Statistics*, 
  97(3), 683-697.
- Hansen, P.R., Lunde, A. & Nason, J.M. (2011). The Model Confidence Set. 
  *Econometrica*, 79(2), 453-497.
- Gneiting, T. & Raftery, A.E. (2007). Strictly Proper Scoring Rules, Prediction, 
  and Estimation. *JASA*, 102(477), 359-378.

## License

Research use only. Not financial advice.
