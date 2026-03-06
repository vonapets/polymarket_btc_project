# Phase 2.5: Profitability Analysis

## Decision Gate: Is 58.1% Accuracy Tradeable?

### ✅ YES — Confirmed Profitable

## Break-Even Analysis

| Fee Scenario | Break-Even Accuracy | EV at 58.1% | Status |
|-------------|---------------------|-------------|--------|
| No fees | 50.0% | +$0.081/trade | ✅ |
| Taker both sides (2%) | **52.0%** | **+$0.059/trade** | ✅ |
| Maker entry + Taker exit | 50.8% | +$0.072/trade | ✅ |
| Builder + Maker | 50.0% | +$0.081/trade | ✅ |

## Sharpe Analysis (at 58.1%, ~100 trades/day)

| Mode | Daily Sharpe | Annual Return |
|------|-------------|---------------|
| Taker | 0.83 | +640% |
| Maker | 0.99 | +766% |

> **Note:** Sharpe < 2.0 target. But this is logistic regression — nonlinear models (GBM, LSTM) should improve significantly.

## Required Accuracy for Sharpe > 2.0

Interpolating from sensitivity curve: **~63-65% accuracy** required for Sharpe > 2.0 in maker mode.

## Edge Mechanism Confirmed

**Volatility-conditioned mean-reversion in BTC 15-min returns:**
- GARCH standardized residuals alone: **55.9% accuracy** (single best feature)
- RSI < 30 → 53.2% Up accuracy | RSI > 70 → 53.1% Down accuracy
- Signal strongest in low-vol regimes (corr -0.071 vs -0.018 in high-vol)
- Time-of-day: 4h UTC (+6.0% edge), 21-22h UTC (+3.8% edge)

## Recommendation: PROCEED to Phase 3

The edge is real, interpretable, and profitable. Phase 3 models (GBM, GARCH-LSTM) should push accuracy toward the 63-65% Sharpe > 2.0 threshold.
