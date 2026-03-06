# Phase 0.5 Summary: Extended Intelligence Gathering

---

## New Strategic Insights

### 🔴 Critical Finding: ML on Pure Binary Option Prediction FAILS
Academic literature (Paper 4) shows that ML models applied to binary option price prediction **do not outperform the ZeroR baseline** on EUR/USD. This means our edge CANNOT come from predicting price alone. It MUST come from:
1. **Information asymmetry** — Binance order flow features that Polymarket participants don't use
2. **Temporal features** — Time-to-expiry creates non-stationary dynamics unique to 15-min markets
3. **Cross-venue information** — Funding rate, OI, liquidations encode institutional positioning

### 🟢 No ML Directional Competitor Exists (Publicly)
All known competitors on Polymarket 15-min markets use either:
- Complete-set arbitrage (gabagool)
- Rule-based TA (FrondEnt)
- 5-second ultra-short-term ML (dev-protocol)
- Market making (poly-maker, mm-bot — unprofitable)

**No public system** combines exchange order flow features with ML for 15-minute Polymarket direction prediction. We are first movers.

### 🟡 Chainlink Oracle Discovery
Polymarket crypto markets settle using **Chainlink BTC/USD price feed on Polygon**, not Binance directly. Any divergence between Binance spot and Chainlink oracle creates settlement risk. Must track both.

### 🟡 Fee Structure Refined
- **Crypto markets have taker fees** (not fee-free like most markets)
- **Maker rebates funded by taker fees** — posting limit orders EARNS rebates
- **Builder Program provides gasless transactions** — eliminates gas cost friction
- **Implication:** Our strategy should prefer maker (limit) orders over taker (market) orders

---

## Methodology Improvements to Incorporate

| Improvement | Source | Implementation Phase |
|-------------|--------|---------------------|
| HAR-RV as primary volatility model (not GARCH) | Academic Paper 3 | Phase 3 (Features) |
| GARCH residuals as ML features | Academic Paper 2 | Phase 3 (Features) |
| GARCH for risk/tail estimation, ML for prediction | Academic Paper 7 | Phase 4 (Strategy) |
| Quantile regression for distributional prediction | Academic Paper 5 | Phase 4 (Strategy) |
| Settlement oracle (Chainlink) tracking | FrondEnt repo | Phase 7 (Execution) |
| Maker-mode execution (earn rebates) | polybot, mm-bot | Phase 7 (Execution) |
| Copy trader defense (wallet obfuscation) | Competitor Analysis | Phase 9 (Live) |

---

## Data Sources to Add Before Phase 1

| Priority | Source | Size | Why |
|----------|--------|------|-----|
| **P0** | archive.pmxt.dev | 1TB+ | L2 orderbook snapshots → order flow feature backtesting |
| **P0** | Chainlink feed spec | – | Document settlement oracle behavior |
| **P1** | HuggingFace Polymarket data | 107GB | Cross-validate Goldsky trade data |
| **P2** | Kaggle market dataset | ~200MB | Quick EDA and market universe exploration |
| **P2** | Dune Analytics dashboards | – | Market intelligence and volume trends |

---

## Risks / Blind Spots Discovered

| Risk | Severity | Mitigation |
|------|----------|------------|
| ML on binary options may not outperform baseline | 🔴 HIGH | Use exchange order flow features (not just price). Validate with Paper 4's methodology. |
| Chainlink-Binance price divergence | 🟡 MEDIUM | Track both feeds. Build divergence into risk model. |
| Copy traders following our wallet | 🟡 MEDIUM | Wallet rotation, trade timing randomization, order splitting |
| 500ms taker delay on Polymarket | 🟡 MEDIUM | Prefer maker orders. Build delay into execution model. |
| Limited historical data (~12 months for 15-min markets) | 🟡 MEDIUM | Use synthetic bracket simulation from Binance data (per btc_market_arb approach) |
| Maker rebate formula changes | 🟢 LOW | Monitor Polymarket announcements |
| Data staleness in resolved markets | 🟢 LOW | Use Goldsky/poly_data pipeline (not CLOB API for historical) |

---

## Gate Check

| Criterion | Status | Evidence |
|-----------|--------|----------|
| btc-15min-bot found or confirmed non-existent | ✅ Confirmed deleted, 4 alternatives found | `reports/repo_analysis/btc_15min_bot.md` |
| 10+ Twitter sources identified with documented alpha | ✅ 14 sources documented | `reports/twitter_sources.md` |
| 5+ additional GitHub repos worth analyzing | ✅ 14 repos/resources documented | `reports/github_extended_sources.md` |
| 5+ relevant academic papers catalogued | ✅ 8 papers catalogued | `reports/academic_sources.md` |
| 3+ new data sources identified | ✅ 7 new sources identified | `reports/additional_data_sources.md` |
| Competing ML approaches documented | ✅ 7 competitors analyzed | `reports/competitor_analysis.md` |

**ALL GATES PASSED ✅ — Ready for Phase 1: Data Infrastructure**
