# Phase 0 Summary: Knowledge Extraction

**Duration:** ~2 hours (compressed from 1-2 day estimate)  
**Status:** ✅ COMPLETE

---

## Key Learnings

### 1. Market Structure — Competitors Are Direction-Agnostic
The dominant trading pattern on Polymarket (gabagool et al.) is **complete-set arbitrage**: buy both UP and DOWN when `bid_up + bid_down < $1.00`. This extracts $40M+ annually but is **direction-agnostic**. Our ML directional strategy does NOT compete with these bots — we are orthogonal.

### 2. The arXiv Paper Confirms Our Thesis
- 86M transactions analyzed (April 2024 – April 2025)
- $39.6M in arbitrage extracted, dominated by political events
- **Sports and crypto markets are underexploited** by arbitrageurs
- Mispricings occur during high-volatility periods — exactly when directional prediction is most valuable
- Buying "NO" positions alone generated $17.3M — pricing asymmetry exists

### 3. Technical Execution Parameters
From polybot and mm-bot analysis:
- **500ms taker delay** on Polymarket (critical for order timing)
- **Wide spreads (>$0.20)** require different quoting logic
- Orders older than 300s should be auto-cancelled
- WebSocket is mandatory for live trading (REST for historical only)
- Gasless trading via Builder Program eliminates gas cost friction

### 4. Data Pipeline is Solved
`poly_data` provides a production-ready pipeline:
- Pre-built S3 snapshot available (saves 2 days of bootstrapping)
- Goldsky subgraph is the authoritative on-chain data source
- `markets.csv` → `orderFilled.csv` → `trades.csv` is the standard flow
- We already have `orderFilled.csv` (78 GB) and `trades.csv` (35 GB) in the workspace

### 5. Market Making is Not Viable (for us)
- poly-maker author explicitly warns: "this bot is not profitable and will lose money"
- Increased competition makes simple MM unprofitable
- Our sub-$1K capital is insufficient for MM anyway
- **Directional prediction is the right approach**

### 6. Code Patterns to Reuse
| Component | Source Repo | What to Adapt |
|-----------|-------------|---------------|
| WebSocket client | discountry-bot | Async orderbook updates, mid-price tracking |
| Market discovery | discountry-bot | 15-min market finding via Gamma API |
| Order signing | discountry-bot / mm-bot | EIP-712 signing for CLOB orders |
| Historical data | poly_data | S3 snapshot + incremental Goldsky updates |
| Strategy spec | polybot | Complete-set edge calculation (as baseline reference) |
| Config management | mm-bot | Pydantic settings pattern |

---

## Deliverables Produced

| Deliverable | Path | Status |
|-------------|------|--------|
| Paper analysis | `reports/paper_analysis.md` | ✅ Complete |
| polymarket-agents review | `reports/repo_analysis/polymarket-agents.md` | ✅ Complete |
| poly_data review | `reports/repo_analysis/poly_data.md` | ✅ Complete |
| polybot review | `reports/repo_analysis/polybot.md` | ✅ Complete |
| discountry-bot review | `reports/repo_analysis/discountry-bot.md` | ✅ Complete |
| kalshi-arb review | `reports/repo_analysis/kalshi-arb.md` | ✅ Complete |
| poly-maker review | `reports/repo_analysis/poly-maker.md` | ✅ Complete |
| mm-bot review | `reports/repo_analysis/mm-bot.md` | ✅ Complete |
| automated-mm review | `reports/repo_analysis/automated-mm.md` | ✅ Complete |
| Data sources inventory | `reports/data_sources.md` | ✅ Complete |
| API patterns | `docs/api_patterns.md` | ✅ Complete |
| Phase summary | `reports/phase_0_summary.md` | ✅ This document |
| Gate check | `reports/phase_0_gate_check.md` | ✅ Complete |

## Implications for Phase 1

1. **Use poly_data's S3 snapshot** as bootstrap (don't re-scrape 78 GB from Goldsky)
2. **Focus on crypto 15-min markets** — the least competed segment
3. **Collect BTC 1-minute OHLCV** as primary feature source (we have 4H, need 1m)
4. **Build DuckDB database** for efficient querying of large datasets
5. **Filter trades to BTC/ETH/SOL/XRP 15-min and 1-hour markets only**
