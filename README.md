# Polymarket BTC Alpha — Research Project

A machine learning research system targeting Bitcoin prediction markets on Polymarket. The project spans two phases of development across two sub-projects: `polymarket-alpha` (the primary ML pipeline) and `btc_market_arb` (a more advanced distributional forecasting framework).

---

## Project Overview

**Goal:** Predict outcomes of BTC binary markets on Polymarket — e.g., "Bitcoin above $100K on March 5?" — and trade when a model's predicted probability diverges sufficiently from the market price.

**Core principle:** The only metric that matters is edge over the market price.

```
edge = model_probability - market_price
```

A model predicting 85% probability has zero edge if the YES token already trades at $0.85. After a 2-cent-per-share taker fee, a model needs edge > 5% to enter a trade. All earlier evaluation was against naive statistical baselines — not market prices. The honest validation framework (built after a self-audit) corrects this.

---

## Repository Structure

```
OPUS 4.6 polymarket/
├── polymarket-alpha/          # Primary ML pipeline (Phase 1–4)
│   ├── data/
│   │   ├── polymarket_alpha.duckdb   # Central DB: 23 tables
│   │   ├── features/                 # Parquet targets + market prices
│   │   └── models/                   # Result JSON files per model
│   ├── src/
│   │   ├── features/pipeline.py      # Phase 2.5 feature pipeline (39 features)
│   │   ├── models/
│   │   │   ├── model_b_daily_direction.py
│   │   │   ├── model_c_daily_level.py
│   │   │   ├── model_d_range.py
│   │   │   └── model_e_monthly.py
│   │   ├── backtesting/honest_validation.py
│   │   ├── data/import_market_trades.py
│   │   └── train_phase4.py           # LSTM + regime LGB (Phase 4)
│   └── reports/
│
├── btc_market_arb/            # Advanced distributional forecasting (Phase 5+)
│   ├── BTC_BRACKET_ARBITRAGE_SPEC.md
│   ├── src/data_collection/
│   │   ├── binance_ohlcv.py
│   │   ├── binance_funding.py
│   │   ├── deribit_data.py           # DVOL + options chain (Breeden-Litzenberger)
│   │   ├── polymarket_brackets.py
│   │   ├── polymarket_trades.py
│   │   ├── cross_asset_data.py
│   │   ├── onchain_data.py
│   │   └── macro_events.py
│   └── data/raw/
│
├── trades.csv                 # 149.5M rows, all Polymarket trades (Nov 2022–Oct 2025)
├── orderFilled.csv            # 299.3M rows, raw Goldsky order fills
└── markets.csv                # 331,370 market metadata rows
```

---

## Raw Data

| File | Rows | Description |
|------|------|-------------|
| `trades.csv` | 149.5M | All Polymarket trades, Nov 2022 – Oct 2025 |
| `orderFilled.csv` | 299.3M | Raw Goldsky blockchain order fills |
| `markets.csv` | 331,370 | Market metadata (question, strike, close time) |

---

## Sub-Project 1: `polymarket-alpha`

### Data Pipeline

The DuckDB database (`polymarket_alpha.duckdb`) contains 23 tables built from raw CSVs:

- **BTC OHLCV**: 1-minute Binance perpetual futures data (2022–2025)
- **Funding rates**: 8-hour Binance perp funding rates
- **Target parquets** (4 files in `data/features/`):

| File | Markets | Description |
|------|---------|-------------|
| `targets_daily_direction.parquet` | ~25K | Was BTC up or down on date X? |
| `targets_daily_level.parquet` | 3,399 | Was BTC above $X at settlement? |
| `targets_range.parquet` | 2,451 | Was BTC between $X and $Y? |
| `targets_monthly.parquet` | 317 | Did BTC reach $X by month end? |

**Trade data coverage for honest validation:**

| Market Type | Markets with VWAP | Coverage | Trades |
|-------------|-------------------|----------|--------|
| Daily Level | 1,713 / 3,399 | 50% | 1.38M |
| Range | 1,142 / 2,451 | 47% | 1.08M |
| Monthly | 273 / 389 | 70% | 2.82M |

---

### Feature Engineering (Phase 2.5)

**39 features** grouped into 4 tiers, built from 1-minute BTC perpetual data:

**PRIMARY — Volatility Structure** (strongest signal)
- GARCH standardized residuals (`garch_std_resid`) — single best feature, 55.9% accuracy alone
- GARCH conditional volatility
- Realized variance at 5m, 15m, 30m, 1h, 4h timeframes
- RV ratios (5m/1h, 15m/4h)
- Garman-Klass and Yang-Zhang volatility estimators (1h, 4h)
- Vol-of-vol, realized vol percentile

**SECONDARY — Mean Reversion** (strongest in low-vol regimes)
- RSI at 5, 14, 28, 56-period (and squared deviation from 50)
- Bollinger Band %B at 20 and 60 periods
- Keltner Channel position
- Return autocorrelation at 30m, 60m, 240m
- Return z-scores at 15m, 60m, 240m

**TERTIARY — Seasonality**
- Hour/day-of-week cyclical encoding (sin/cos)

**SUPPLEMENTARY — Order Flow**
- Taker buy ratio (15m)
- Funding rate z-score

Key empirical finding: mean-reversion signal is 4x stronger in low-vol regimes (corr -0.071 vs -0.018 in high-vol).

---

### Models

#### Model A (Deprecated)
Not documented — predates the current pipeline.

#### Model B — Daily Direction
**Task:** "Will BTC close higher or lower today?"
**Architecture:** Walk-forward LightGBM + Logistic Regression, 5-fold time series CV
**Features:** 13 daily OHLCV + 7 engineered (RSI, BB %B, return z-score, funding rate)

| Metric | LightGBM | LogReg |
|--------|----------|--------|
| Mean Accuracy | 64.7% | 62.7% |
| Mean AUC | 0.686 | 0.680 |
| Reported Sharpe | 11.64 | 8.29 |

**Top features:** `funding_rate_daily`, `return_zscore_20`, `return_1d`, `rsi_14`

> **Critical flaw:** The Sharpe of 11.64 was computed from only 44 filtered trades with threshold snooping on the test set. This is pure noise. Model B was never tested against actual Polymarket prices (no VWAP data existed for direction markets at time of evaluation).

---

#### Model C — Daily Level (Binary Option)
**Task:** "Will BTC be above $X at settlement?"
**Architecture:** LightGBM + Logistic Regression on moneyness + vol features
**Key features:** Vol-adjusted moneyness (`moneyness_div_rv_5d/20d`), `hl_range_1d`, `taker_buy_ratio_1d`, `return_1d`
**Samples:** 3,382 markets (2023–2026), 50% VWAP coverage

**Pre-audit metrics (misleading):**

| Metric | LightGBM | LogReg | Naive Baseline |
|--------|----------|--------|----------------|
| Brier | 0.114 | 0.108 | 0.250 |
| AUC | 0.917 | 0.936 | — |

> **Critical flaw:** AUC of 0.94 is largely explained by a trivial rule — "if BTC is already above the strike 24h before settlement, predict YES" achieves ~84.9% accuracy. The model learned moneyness, which is nearly deterministic at low/high moneyness values. This is not predictive skill.

**Honest Validation Result (vs VWAP market prices):**

| Metric | Value |
|--------|-------|
| Markets with VWAP | 1,348 / 3,382 |
| Trades taken (edge > 5%) | 1,224 |
| Net P&L | **-$49.45** |
| Mean P&L per trade | -$0.040 |
| Win rate | 13.9% |
| Sharpe | -0.135 |
| Bootstrap 95% CI (Sharpe) | [-0.196, -0.078] — excludes zero downward |

**Verdict: FAILS. Negative edge. CI confirms the model loses money vs market prices.**

---

#### Model D — Range (Double Barrier)
**Task:** "Will BTC be between $X and $Y at settlement?"
**Architecture:** Decomposes P(in range) = P(BTC < upper) - P(BTC < lower), each modeled with LightGBM
**Key features:** `center_mono_div_rv_5d/20d`, `range_width_pct`, `abs_center_mono`
**Samples:** 2,439 markets, 47% VWAP coverage

**Pre-audit metrics:**

| Metric | LightGBM | LogReg | Naive Baseline |
|--------|----------|--------|----------------|
| Brier | 0.101 | 0.174 | 0.101 |
| AUC | 0.693 | 0.750 | — |

> **Critical flaw:** LightGBM Brier of 0.101 is essentially identical to the naive baseline of 0.101 (always predict the base rate). The model was passed on absolute Brier gate criteria without comparison to a proper baseline.

**Honest Validation Result (vs VWAP market prices):**

| Metric | Value |
|--------|-------|
| Markets with VWAP | 920 / 2,439 |
| Trades taken (edge > 5%) | 786 |
| Net P&L | **-$12.31** |
| Mean P&L per trade | -$0.016 |
| Mean edge | +0.117 (model sees edge but it's miscalibrated) |
| Sharpe | -0.046 |
| Bootstrap 95% CI (Sharpe) | [-0.125, +0.027] — straddles zero |

**Verdict: FAILS. CI includes zero — no statistical evidence of edge.**

---

#### Model E — Monthly Target (Path-Dependent)
**Task:** "Will BTC touch $X at any point this month?"
**Architecture:** Black-Scholes barrier model + LightGBM, modeled as no-touch option
**Key features:** `vol_annual`, `dte`, `moneyness`, `bs_touch_prob`
**Samples:** 317 markets (only ~26 positive examples per CV fold)

**Pre-audit metrics:**

| Metric | LightGBM | LogReg | BS Model | Naive |
|--------|----------|--------|----------|-------|
| Brier | 0.189 | 0.272 | 0.286 | 0.187 |
| AUC | 0.680 | 0.757 | — | — |

> **Critical flaws:** (1) LightGBM Brier 0.189 vs naive baseline 0.187 — no improvement. (2) Only 317 samples means ~26 positives per fold; AUC ranges from 0.52 to 0.96 across folds — pure noise from random fold composition.

**Honest Validation Result (vs VWAP market prices):**

| Metric | Value |
|--------|-------|
| Markets with VWAP | 121 / 317 |
| Trades taken | 109 (below 200 minimum) |
| Net P&L | -$0.64 |
| Mean P&L per trade | -$0.006 |
| Sharpe | -0.014 |
| Bootstrap 95% CI | Not computable — insufficient trades |

**Verdict: FAILS. Insufficient trade count for statistical inference. Sample size too small.**

---

### Phase 3 — BTC Short-Term Direction (Intraday)

Operating on 1-minute OHLCV data with the Phase 2.5 feature pipeline, 25,576 samples:

| Model | Accuracy | AUC | Sharpe | Annual Return |
|-------|----------|-----|--------|---------------|
| Logistic Regression (Vol only) | 55.7% | 0.576 | 0.63 | 5.2% |
| **LightGBM** | **57.6%** | **0.605** | **1.10** | **9.1%** |
| XGBoost | 56.8% | 0.594 | 0.89 | 7.4% |
| GBM Blend | 57.5% | 0.603 | 1.03 | 8.5% |
| Meta-Stack | 54.4% | 0.565 | 0.39 | 3.2% |

> **Note:** Phase 3 Sharpe figures are computed against self-generated trade signals (not Polymarket prices). The direction model predicts BTC intraday movement, not Polymarket market outcomes directly. These figures have not been validated against VWAP market prices.

---

### Phase 4 — LSTM + Regime-Conditioned Models

**Architecture:** LSTM sequence model on rolling window of Phase 2.5 features, separate low-vol / high-vol regime models, confidence-threshold trading.

**Target:** Sharpe > 2.0

| Model | Accuracy | AUC | Max Sharpe | Trade Rate |
|-------|----------|-----|------------|------------|
| Full LGB v3 | 58.1% | 0.602 | 4.11 | 2.4% |
| Regime Hybrid | 56.0% | 0.578 | 1.41 | 34.4% |
| LSTM | 53.0% | 0.547 | 0.68 | 33.2% |
| Meta P4 | 54.1% | 0.561 | 4.09 | 1.1% |

> **Critical flaw:** The Sharpe figures of 4.1 for Full LGB v3 and Meta P4 are achieved at a 2.4% and 1.1% trade rate respectively — classic threshold snooping. The model cherry-picks only its highest-confidence predictions from the test set.

**Honest Validation of Phase 4 (vs bracket market VWAP prices):**

| Metric | Value |
|--------|-------|
| Markets tested | 324 |
| Markets with VWAP | 212 |
| Trades taken (edge > 5%) | **10** |
| Net P&L | +$1.79 |
| Sharpe | 0.32 (warning: < 200 trades) |

**Verdict: INCONCLUSIVE. Only 10 trades — statistically meaningless. Positive P&L is consistent with noise.**

---

### Honest Validation Framework

Built in `src/backtesting/honest_validation.py` to address all audit failures:

**What it fixes:**
1. **No market price comparison** → Edge = `model_prob - vwap_yes`; P&L computed against VWAP
2. **Sharpe from 44 trades** → Require >= 200 trades; flag with warning if below
3. **Test-set early stopping (data leakage)** → 3-way split: train / validation / test per fold
4. **No confidence intervals** → Bootstrap 1,000 resamples for 95% CI on Sharpe, edge, P&L

**Key parameters:**
- Fee: $0.02 per share (2¢ conservative taker estimate)
- Edge threshold: ±5% (model must be at least 5pp away from market price to trade)
- Min trades for valid Sharpe: 200

**Gate criteria (all must pass):**
1. `edge_positive_after_costs`: mean P&L per trade > 0
2. `sharpe_ge200_trades`: n_trades >= 200
3. `ci_excludes_zero`: bootstrap 95% CI on Sharpe does not include 0

**No model has passed all three gates.**

---

## Sub-Project 2: `btc_market_arb`

A research framework for **conditional density estimation** of BTC bracket markets — the more rigorous successor approach to polymarket-alpha's binary classification.

### Research Question

> Can we construct a probability distribution P(S_T in [L_i, U_i] | data) that systematically outprices the Polymarket crowd, generating positive expected value after transaction costs?

Each Polymarket bracket market is equivalent to a **digital range option**. The fair value is:

```
V_bracket = P^Q(S_T in [L, U])
```

where P^Q is the risk-neutral probability. This is simply the probability that BTC settles within the bracket.

### Three Pricing Approaches

**Method 1 — Breeden-Litzenberger (1978)**
- Extract the risk-neutral density from Deribit BTC options via the second derivative of call prices w.r.t. strike
- Integrate over bracket bounds to get market-implied bracket probabilities
- Gold standard approach — directly extracts the market's consensus distribution

**Method 2 — Parametric Conditional Density**
- Forecast distribution parameters (mu, sigma, nu) conditional on features
- Assumes Student-t or Normal Inverse Gaussian returns
- Compute bracket probabilities analytically

**Method 3 — Quantile Regression Forest/LightGBM**
- Non-parametric: estimate conditional quantiles at tau = {0.01, 0.025, ..., 0.975, 0.99}
- Interpolate to reconstruct the full CDF
- Integrate CDF over bracket bounds

### Historical Backtesting Problem

BTC bracket markets (multi-bracket format) only began on **February 21, 2025**. To backtest further back, three synthetic history methods are proposed:

- **Method A (Gold Standard):** Use historical Deribit options (available since 2019) to extract risk-neutral density, add calibrated noise from 2025 Polymarket spread/behavioral data
- **Method B (Extended History):** GARCH/HAR-RV vol forecasts → parametric distributions → bracket probabilities. Available back to 2013+
- **Method C (Empirical Calibration):** Learn mapping `P_market = g(P_fair, TTL, liquidity, distance_from_spot)` from 2025 data, apply to historical fair values

### Data Collection Scripts

| Script | Purpose |
|--------|---------|
| `binance_ohlcv.py` | Multi-timeframe BTC/ETH OHLCV (1m, 5m, 15m, 1h, 4h, 1d) from 2017 |
| `binance_funding.py` | 8-hour funding rates + open interest (2019+) |
| `deribit_data.py` | DVOL index + full options chain snapshots |
| `polymarket_brackets.py` | Bracket market metadata from Gamma API |
| `polymarket_trades.py` | Process 149.5M raw Goldsky fills → OHLCV |
| `polymarket_prices.py` | CLOB API price history |
| `cross_asset_data.py` | SPY, DXY, GLD, TLT, VIX, ETH (Yahoo Finance) |
| `onchain_data.py` | CoinMetrics BTC network metrics |
| `macro_events.py` | FOMC/CPI event calendar from FRED |
| `binance_btc_complete.py` | Complete 4h OHLCV backfill (2017–present, ~18,762 candles) |

### Target Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| CRPS | < unconditional baseline | Continuous Ranked Probability Score |
| Brier Score | < 0.20 per bracket | MSE of probability vs binary outcome |
| Log Score | > -2.0 | -log(P_hat(realized bracket)) |
| Calibration | 45-degree line | PIT histogram uniformity test |
| Sharpe (post-cost) | > 2.0 | Annualized risk-adjusted return |
| Max Drawdown | < 20% | Worst peak-to-trough |

---

## Summary of Findings

### What Was Found

| Finding | Detail |
|---------|--------|
| GARCH residuals are the strongest signal | `garch_std_resid` alone achieves 55.9% accuracy on BTC direction |
| Mean reversion is regime-dependent | Correlation -0.071 in low-vol vs -0.018 in high-vol regimes |
| LightGBM is better than LSTM | 57.6% accuracy vs 53.0% on the direction task |
| Time-of-day effects exist | 4h UTC (+6.0%), 21-22h UTC (+3.8%) above-baseline win rates |
| Funding rate is top daily feature | Most important feature for Model B direction prediction |

### What Did Not Work (Honest Results)

| Model | Task | Trades | Net P&L | Sharpe | Verdict |
|-------|------|--------|---------|--------|---------|
| Model C | Daily Level (above $X) | 1,224 | -$49.45 | -0.135 | FAIL — negative edge |
| Model D | Range ($X to $Y) | 786 | -$12.31 | -0.046 | FAIL — CI includes 0 |
| Model E | Monthly Touch | 109 | -$0.64 | -0.014 | FAIL — < 200 trades |
| Phase 4 | Bracket (LGB v3) | 10 | +$1.79 | 0.32 | INCONCLUSIVE |

**No model has demonstrated statistically significant positive edge over Polymarket prices.**

### Root Causes of Initial Overestimation

1. **Threshold snooping:** Sharpe figures were computed by scanning thresholds on the test set (Model B: 11.64 Sharpe from 44 trades)
2. **Trivially explained AUC:** Model C's AUC of 0.94 is driven by moneyness — a near-deterministic feature at extreme strikes
3. **Wrong baseline:** Model D's Brier of 0.101 was claimed as a pass, but the naive baseline is also 0.101
4. **Sample size:** Model E has 317 samples total with only ~26 positives per CV fold — results are pure noise
5. **Data leakage:** LightGBM early stopping used test set data across all models
6. **No market price comparison:** None of the original models were compared to the Polymarket VWAP price — the only comparison that determines real trading edge

---

## What Needs to Happen Next

The project is at a decision point. The honest validation infrastructure is built and the flaws are understood.

### Immediate Steps

1. **Collect more VWAP data.** Model B (direction markets) has zero honest validation because no trade VWAP exists for those markets. Running `import_market_trades.py` with broader filters would expand coverage.

2. **Investigate Model D's miscalibration.** Mean edge is +0.117 (model sees large edge) but P&L is -$0.016 per trade. This mismatch suggests the model's probabilities are systematically wrong in the direction of existing market prices — likely because the market already prices in most of the moneyness signal.

3. **Implement btc_market_arb pricing.** The Breeden-Litzenberger approach (extracting risk-neutral density from Deribit options) would provide a true market-independent baseline that is theoretically grounded. If the options-implied probabilities differ from Polymarket prices, that is a genuine arbitrage signal.

4. **HAR-RV baseline for Model D.** Before adding ML complexity, test whether a simple GARCH/HAR-RV volatility model produces better-calibrated bracket probabilities than LightGBM.

5. **Expand Phase 4 bracket testing.** Only 10 trades were generated by Phase 4 on bracket markets. Lowering the edge threshold from 5% to 3% would generate more trades, though it would also increase noise.

### Longer-Term

- Implement walk-forward backtesting with the `PurgedTimeSeriesSplit` class across all models before any live trading
- Add the Diebold-Mariano test and Model Confidence Set for formal model comparison
- Build the synthetic bracket history using Deribit DVOL data (Method B) for pre-2025 backtesting
- Calibrate models with Platt scaling or isotonic regression — raw LightGBM probabilities are not well-calibrated for this task

---

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Database | DuckDB (columnar, handles 149M row CSV streaming) |
| Features | pandas, numpy, custom GARCH implementation |
| Models | LightGBM, XGBoost, scikit-learn, PyTorch (LSTM) |
| Validation | Custom bootstrap CI, purged time-series CV |
| Data sources | Binance REST API, Deribit REST API, Polymarket Gamma API, Goldsky (on-chain) |
| Device | Apple MPS (GPU-accelerated PyTorch on M-series Mac) |

---

## Key Principle

> A model that predicts "85% chance BTC above $100K" has zero edge if the YES token already trades at $0.85. Models are only useful if their probability estimates differ from market prices by more than transaction costs — and this difference must be systematically correct, not noise.

---

*Research use only. Not financial advice. Data coverage: Nov 2022 – Mar 2026.*
