# Polymarket Alpha — Project Context for AI Assistants

## What This Project Is

A Polymarket ML trading system targeting BTC binary markets. The system predicts outcomes of markets like "Bitcoin above $100K on March 5?" and trades when model probability differs from market price.

## Current State (as of 2026-03-04)

### What Works
- **Data pipeline**: 23 tables in DuckDB, 149.5M trade rows in `trades.csv`, 331K markets
- **Feature engineering**: Phase 2.5 pipeline with 39 features (vol + mean-reversion)
- **Target generation**: 4 parquet files in `data/features/` covering Daily Direction (25K), Daily Level (3.4K), Range (2.4K), Monthly (317)

### What Was Built But Has Known Flaws
- **Models B-E** in `src/models/` — trained but validated against wrong baselines
- **`honest_validation.py`** in `src/backtesting/` — framework built, not yet run
- **`import_market_trades.py`** in `src/data/` — script built, not yet run

### Critical Audit Findings (READ THIS FIRST)

A thorough self-audit identified **fatal methodology flaws** in the initial model evaluation:

1. **Model B Sharpe of 11.64** was computed from only 44 trades with threshold snooping and √252 annualization — pure noise
2. **Model C AUC of 0.94** is trivially explained — a naive rule "if BTC already above strike 24h before settlement, predict above" gets 84.9% accuracy. The model was never compared to market prices
3. **Model D Brier of 0.104** is actually **worse than the naive baseline** (0.101 = always predict base rate). It was passed on bogus absolute gate criteria
4. **Model E** has only 317 samples (~26 positive per CV fold). Results range from AUC 0.52 to 0.96 across folds — pure noise
5. **All models** used test set for LightGBM early stopping (data leakage)
6. **No model** was compared to Polymarket market prices (the only comparison that determines real edge)

Full audit: see `critical_audit.md` in the Gemini brain directory.

### What Needs to Happen Next

**Step 1**: Run `import_market_trades.py` to generate `market_prices.parquet` (VWAP from 5.28M matched trades)

**Step 2**: Run Models C, D, E with their `honest_eval()` functions to get edge-vs-market results

**Step 3**: Based on honest results, decide which models (if any) have genuine edge over market prices

### Key Principle
**The only metric that matters is: does the model outperform the Polymarket market price?** A model that predicts "85% chance BTC above $100K" has zero edge if the YES token already trades at $0.85. Edge = model_prob − market_price. If edge is not positive after costs, the model is useless regardless of accuracy or AUC.

## Architecture

```
polymarket-alpha/
├── data/
│   ├── polymarket_alpha.duckdb          # Central database (23 tables)
│   ├── features/                        # Parquet files (targets, features, market_prices)
│   └── models/                          # Model results JSON
├── src/
│   ├── data/
│   │   ├── build_market_targets_fast.py # Generates 4 target parquets
│   │   ├── import_market_trades.py      # Imports trade VWAPs → market_prices.parquet
│   │   └── collect_daily_ohlcv.py       # BTC daily OHLCV 2022+
│   ├── models/
│   │   ├── model_b_daily_direction.py   # Daily Up/Down
│   │   ├── model_c_daily_level.py       # BTC above $X (binary option)
│   │   ├── model_d_range.py             # BTC between $X-$Y (double barrier)
│   │   └── model_e_monthly.py           # Will BTC reach $X (no-touch option)
│   ├── backtesting/
│   │   └── honest_validation.py         # Edge calc, bootstrap CI, purged CV
│   ├── features/pipeline.py             # Phase 2.5 feature pipeline
│   └── train_phase4.py                  # Phase 4 LSTM + regime LGB (bracket model)
└── reports/
```

## Raw Data Files (Root)
- `trades.csv` — 149.5M rows, all Polymarket trades (Nov 2022 – Oct 2025)
- `orderFilled.csv` — 299.3M rows, raw order fills from Goldsky
- `markets.csv` — 331,370 rows, all market metadata

## Trade Data Coverage for Validation
| Market Type | Markets with Trades | Coverage | Trades |
|---|---|---|---|
| Daily Level | 1,713 / 3,399 | 50% | 1.38M |
| Range | 1,142 / 2,451 | 47% | 1.08M |
| Monthly | 273 / 389 | 70% | 2.82M |
