# Methodology Changelog

> Audit trail documenting the evolution of the Polymarket Alpha ML trading system methodology. Each entry records what changed, why, and the evidence supporting the change.

---

## Changelog Entry 1: Phase 0.6 Intelligence-Driven Thesis Refinement

**Date:** 2026-03-04  
**Phase:** 0.6 (Specification Update)  
**Trigger:** Phase 0.5 Extended Intelligence Gathering findings  
**Impact:** FUNDAMENTAL — Changes primary edge hypothesis

---

### Original Approach (Pre-Phase 0.5)

**Thesis:** Predict Polymarket volatility using traditional financial ML models (GARCH, HAR-RV, LSTM, TFT) trained on Polymarket price and orderbook data. Extract edge from superior volatility forecasting.

**Feature hierarchy:**
1. Logit-transformed Polymarket prices
2. Volatility estimators (Yang-Zhang, Garman-Klass, Parkinson)
3. HAR-RV components (daily, weekly, monthly)
4. Orderbook features (spread, depth imbalance)
5. Time-to-resolution features

**Data sources:** Polymarket CLOB API, Gamma API, Goldsky subgraph

**Execution:** TWAP executor with Fill-or-Kill orders

**Cost model:** ~4-5 cents/share estimated spread cost, Polygon gas fees

---

### Phase 0.5 Findings That Changed the Approach

| Finding | Source | Impact |
|---------|--------|--------|
| ML on pure binary option price patterns fails to beat ZeroR baseline | arXiv 2024 (EUR/USD binary options study) | 🔴 CRITICAL — Invalidates pure price-pattern approach |
| No public ML competitor uses exchange order flow for Polymarket prediction | GitHub analysis of 14 repos + 7 competitors | 🟢 Confirms unique opportunity |
| Polymarket settles via Chainlink oracle, not Binance spot | FrondEnt/PolymarketBTC15mAssistant repo | 🟡 New risk factor to model |
| Crypto markets have taker fees but maker rebates | Polymarket docs + Builder Program analysis | 🟡 Changes cost model significantly |
| Builder Program provides gasless transactions | Polymarket Builder Program documentation | 🟢 Reduces execution costs to near-zero |
| HAR-RV outperforms GARCH for intraday crypto data | Scielo 2024 academic study | 🟡 Changes model priority |
| GARCH-LSTM hybrids outperform standalone models | Attanasio & Palmucci, MDPI 2024 | 🟡 Validates hybrid approach |
| Complete-set arb (gabagool) is direction-agnostic | polybot EXAMPLE_STRATEGY_SPEC.md | 🟢 Our directional approach is orthogonal |
| archive.pmxt.dev has 1TB+ free L2 orderbook data | Reddit + community reports | 🟢 Enables order flow backtesting |
| $40M in arbitrage extracted on Polymarket (2024-2025) | arXiv:2508.03474 | 🟡 Landscape is competitive for arb but not for directional |

---

### Updated Approach (Post-Phase 0.6)

**Thesis:** Predict Polymarket 15-minute market direction using **exchange microstructure features** (Binance perpetual orderbook imbalance, funding rate, open interest, liquidation cascades) that are unavailable to or not used by Polymarket participants. The edge comes from cross-venue information asymmetry, not price pattern recognition.

**Feature hierarchy (REORDERED):**
1. **PRIMARY — Exchange Order Flow** (OB imbalance, funding rate z-score, OI momentum, liquidation pressure, basis spread, taker buy/sell ratio)
2. **SECONDARY — Volatility Structure** (HAR-RV at 5m/15m/1h/4h, GARCH conditional variance as feature, Yang-Zhang)
3. **TERTIARY — Price Patterns** (⚠️ Explicitly noted as insufficient alone; logit price, spread, depth imbalance)
4. **SUPPLEMENTARY — Macro/Sentiment** (VIX, DXY, FOMC, on-chain metrics)

**Data sources (EXPANDED):**
- Binance/OKX perpetual orderbook (100ms WebSocket) — NEW
- Binance funding rate + open interest + long/short ratio — NEW
- archive.pmxt.dev L2 orderbook snapshots (1TB+) — NEW
- HuggingFace Polymarket dataset (107GB) — NEW
- Chainlink BTC/USD oracle feed — NEW
- Polymarket CLOB API, Gamma API, Goldsky subgraph (unchanged)

**Execution (UPDATED):**
- MakerModeExecutor replaces TWAPExecutor
- Prefer limit orders (earn maker rebates)
- Builder Program gasless transactions
- 500ms taker delay awareness
- Anti-crossing logic

**Cost model (UPDATED):**
- Maker mode: negative effective fee (earn rebates)
- Gas: $0 (Builder Program)
- Round-trip: ~2-3 cents/share (down from 4-5)

**Validation (STRENGTHENED):**
- Mandatory ZeroR baseline comparison
- Order flow feature ablation study
- Exchange feature contribution quantification
- Diebold-Mariano test vs baseline
- Deflated Sharpe ratio for multiple testing

**Risk management (NEW):**
- Chainlink-Binance price divergence tracking
- Copy trader defense (wallet obfuscation)
- 500ms taker delay in execution model

---

### Rationale for Each Change

1. **Feature reordering:** The academic finding that ML on binary option prices fails to beat ZeroR is the single most important input. It means our edge MUST come from information not available in price alone. Exchange order flow provides this — it's a leading indicator of price direction that Polymarket participants don't incorporate.

2. **Maker-mode execution:** The discovery that Polymarket crypto markets have taker fees but maker rebates fundamentally changes the execution model. Posting limit orders is not just cheaper — it EARNS money. Combined with gasless transactions from the Builder Program, our cost per trade drops from ~5 cents to ~2-3 cents.

3. **Chainlink oracle tracking:** The settlement reference is not Binance spot but Chainlink on Polygon. Any systematic divergence between these creates both risk (wrong predictions) and opportunity (predictable divergence patterns).

4. **ZeroR baseline mandate:** Given the academic evidence, we must prove our model beats this trivial baseline before any claims of edge. The ablation study must furthermore prove that exchange order flow features are the primary source of that edge.

---

## Changelog Entry 2: Phase 2.5 Empirical Pivot — Volatility + Mean-Reversion

**Date:** 2026-03-04  
**Phase:** 2.5 (Thesis Pivot & Edge Validation)  
**Trigger:** Phase 2 EDA ablation study contradicted Phase 0.6 hypothesis  
**Impact:** FUNDAMENTAL — Reverses feature priority ordering

---

### Original Hypothesis (Phase 0.6)
- **Edge source:** Exchange order flow features (taker imbalance, funding rate, OI)
- **Rationale:** Academic literature on binary options + competitive gap analysis
- **Expected outcome:** Order flow features as PRIMARY edge driver

### Empirical Finding (Phase 2 EDA)

| Feature Set | Accuracy | AUC | vs ZeroR |
|------------|----------|-----|----------|
| NO PRIMARY (no order flow) | **58.1%** | 0.611 | **+8.0%** |
| ALL features (55) | 57.7% | 0.610 | +7.6% |
| SECONDARY only (volatility) | 55.7% | 0.576 | +5.6% |
| TERTIARY only (price) | 52.3% | 0.532 | +2.2% |
| PRIMARY only (order flow) | 50.8% | 0.514 | +0.7% |
| ZeroR (majority) | 50.1% | 0.500 | baseline |

> [!CAUTION]
> Order flow features **hurt** performance. Removing them improved accuracy from 57.7% → 58.1%.
> Order flow alone barely beats random (50.8% vs 50.1%).

### Deep Dive Findings

**1. Mean-Reversion Signal (RSI → Direction correlation: -0.045)**
- Lag decay: -0.045 → -0.035 → -0.028 (lags 0-2), signal persists across periods
- Threshold effects: RSI <30 → 53.2% Up accuracy; RSI >70 → 53.1% Down accuracy
- **Strongest in low-vol regimes** (correlation -0.071 at Q1 vol vs -0.018 at Q5)
- Time-of-day: 4h UTC has +6.0% edge, 21-22h UTC has +3.8% edge

**2. GARCH Standardized Residuals = Single Best Feature**
- 55.9% accuracy alone (beats entire PRIMARY tier)
- Measures "shock normalized by current volatility regime"
- Captures: extreme positive shocks → predict reversal down (and vice versa)

**3. Volatility MI Peaks at 4H Horizon**
- Top MI: `gk_vol_4h` (0.034), `rv_4h` (0.033), `yz_vol_4h` (0.032)
- But single-feature accuracy ≈ 50% — vol features need ensemble/interaction

**4. Profitability Confirmed**
- Break-even accuracy: 52.0% (taker both sides, 2% fee)
- At 58.1%: EV = +$0.059/trade, Sharpe ≈ 0.83 (taker), 0.99 (maker)

### Updated Hypothesis (Post-Phase 2.5)

**Edge source:** Volatility-conditioned mean-reversion in BTC 15-minute returns.

**Mechanism:** BTC exhibits systematic high-frequency over-reaction followed by reversal. This effect is:
1. Captured by RSI, BB position, and return z-scores (mean-reversion indicators)
2. Conditioned by GARCH standardized residuals (shock-relative-to-regime)
3. Strongest during low-volatility periods (signal-to-noise is higher)
4. Has time-of-day seasonality (Asian/London session transitions)

**Feature priority (REORDERED):**
1. **PRIMARY — Volatility Structure** (GARCH std resid, HAR-RV, Yang-Zhang, Garman-Klass)
2. **SECONDARY — Mean-Reversion** (multi-TF RSI, BB %B, Keltner, return z-score, autocorrelation)
3. **TERTIARY — Seasonality** (hour-of-day, day-of-week cyclical encoding)
4. **SUPPLEMENTARY — Order Flow** (retain top 3: taker_buy_ratio_15m, funding_rate_zscore)

**Implications:**
- ✅ Deprioritize real-time Binance orderbook WebSocket collection
- ✅ Focus feature engineering on volatility estimators + mean-reversion indicators
- ✅ Add time-of-day conditioning to model (Asian session = strongest signal)
- ✅ GARCH standardized residuals validated as core feature — keep in all models

---

## Future Entries

*New entries will be added as the methodology evolves through Phases 3-10.*
