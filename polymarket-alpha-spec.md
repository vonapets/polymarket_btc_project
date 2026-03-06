# Polymarket Alpha: Institutional-Grade ML Trading System
## Complete Project Specification for Autonomous Agent Execution

**Version:** 1.0.0  
**Created:** 2026-03-04  
**Author:** Vlad (Human) + Claude (AI)  
**Purpose:** This document provides complete specifications for AI agents to build a hedge-fund-grade ML trading system for Polymarket.

---

## TABLE OF CONTENTS

1. [Project Overview](#project-overview)
2. [Agent Instructions](#agent-instructions)
3. [Knowledge Base & Resources](#knowledge-base--resources)
4. [Phase 0: Knowledge Extraction](#phase-0-knowledge-extraction)
5. [Phase 1: Data Infrastructure](#phase-1-data-infrastructure)
6. [Phase 2: Exploratory Data Analysis](#phase-2-exploratory-data-analysis)
7. [Phase 3: Feature Engineering](#phase-3-feature-engineering)
8. [Phase 4: Strategy Development](#phase-4-strategy-development)
9. [Phase 5A: Backtesting Framework](#phase-5a-backtesting-framework)
10. [Phase 5B: Execution Reality Modeling](#phase-5b-execution-reality-modeling)
11. [Phase 5C: Capacity Analysis](#phase-5c-capacity-analysis)
12. [Phase 5D: Risk Analytics](#phase-5d-risk-analytics)
13. [Phase 5E: Stress Testing](#phase-5e-stress-testing)
14. [Phase 5F: Regime Analysis](#phase-5f-regime-analysis)
15. [Phase 6A: Statistical Validation](#phase-6a-statistical-validation)
16. [Phase 6B: Operational Risk Analysis](#phase-6b-operational-risk-analysis)
17. [Phase 7A: Paper Trading](#phase-7a-paper-trading)
18. [Phase 7B: Model Governance](#phase-7b-model-governance)
19. [Phase 7C: Code Quality & Testing](#phase-7c-code-quality--testing)
20. [Phase 8A: Live Deployment](#phase-8a-live-deployment)
21. [Phase 8B: Investment Memo](#phase-8b-investment-memo)
22. [Phase 9: Monitoring Dashboard](#phase-9-monitoring-dashboard)
23. [Phase 10: Post-Deployment Review](#phase-10-post-deployment-review)
24. [Final Deployment Checklist](#final-deployment-checklist)
25. [Project Structure](#project-structure)

---

## PROJECT OVERVIEW

### What We're Building

An ML-based directional trading system for Polymarket prediction markets, focusing on:
- Crypto 15-minute markets (BTC, ETH, SOL, XRP up/down)
- Crypto 1-hour markets
- Crypto daily brackets
- Financial markets (Fed rates, stocks) — later phase

### Core Thesis

Polymarket crypto prices **lag behind exchange prices** (Binance, OKX) by seconds to minutes. An ML model trained on exchange data (order flow, momentum, volatility) can predict Polymarket outcomes *before* the market prices them correctly.

### Why This Can Work

1. Arbitrage bots (gabagool, etc.) are direction-agnostic — they don't compete with us
2. The 15-min markets provide ~96 training samples per day per asset
3. Fast feedback loop enables rapid iteration
4. Under $1K capital means we compete on intelligence, not capital

### Project Philosophy

**Research-first.** We do NOT deploy until we have:
1. Statistically validated edge (p < 0.05)
2. Walk-forward out-of-sample Sharpe > 1.5
3. Robustness across market regimes
4. Realistic transaction cost modeling
5. Stress testing passed
6. Paper trading confirms backtest

The goal is to build a system that a hedge fund quant would respect and approve for capital deployment.

### Operator Context

- **Capital:** Under $1K (competing on intelligence, not capital)
- **Time:** 10-20 hours/week active involvement
- **Skill Level:** Intermediate ML/coding
- **Goal:** Build a profitable system, not academic research
- **Risk Tolerance:** Willing to lose the capital, but want rigorous process

---

## AGENT INSTRUCTIONS

### How to Use This Document

This document is designed for AI agents (Claude Opus 4.6 or similar) to execute autonomously. Each phase has:

1. **Objectives:** What must be accomplished
2. **Tasks:** Specific actions to take
3. **Deliverables:** Files/artifacts that must be produced
4. **Gate Criteria:** Conditions that must pass before proceeding
5. **Estimated Time:** Expected duration

### Execution Rules

1. **Execute phases sequentially.** Do not skip phases.
2. **Complete all deliverables.** Each phase has specific outputs required.
3. **Pass all gates.** If a gate fails, stop and report to the human operator.
4. **Document everything.** Create reports as specified in each phase.
5. **Ask for clarification** if instructions are ambiguous.
6. **Commit frequently.** Use git to track all changes.

### Phase Execution Protocol

When starting a new phase:

```
1. Read the phase specification completely
2. List all tasks and deliverables
3. Create a phase execution plan
4. Execute tasks in logical order
5. Validate deliverables against requirements
6. Run gate checks
7. If gates pass: create summary report, proceed to next phase
8. If gates fail: document failures, report to human, await instructions
```

### Communication Protocol

After completing each phase, produce:
- `reports/phase_N_summary.md` — What was done, key findings
- `reports/phase_N_gate_check.md` — Gate criteria and pass/fail status

If blocked or uncertain:
- Document the blocker in `reports/blockers.md`
- Propose solutions if possible
- Wait for human input before proceeding

---

## KNOWLEDGE BASE & RESOURCES

### Academic Foundation

**Paper: "Unravelling the Probabilistic Forest: Arbitrage in Prediction Markets"**
- **arXiv:** https://arxiv.org/abs/2508.03474
- **Key Findings:**
  - Analyzed 86 million Polymarket transactions (April 2024 - April 2025)
  - Found $40M in arbitrage profits extracted
  - Top trader made $2M from 4,049 trades ($496/trade average)
  - Key algorithms: Frank-Wolfe optimization, Bregman projections
  - Two arbitrage types: Market Rebalancing (single market) and Combinatorial (multi-market)
- **ACTION:** Download PDF and extract insights about market structure, pricing patterns, and inefficiencies

### GitHub Repositories

**TIER 1: ESSENTIAL — Clone and deeply analyze**

| Repository | URL | Purpose | Priority |
|------------|-----|---------|----------|
| Polymarket Agents | https://github.com/Polymarket/agents | Official AI agent framework | P0 |
| poly_data | https://github.com/warproxxx/poly_data | Historical data via Goldsky | P0 |
| polybot | https://github.com/ent0n29/polybot | Full infrastructure example | P0 |

**TIER 2: IMPLEMENTATION PATTERNS — Clone and review**

| Repository | URL | Purpose | Priority |
|------------|-----|---------|----------|
| BTC 15-min Bot | https://github.com/solyassa/Polymarket-trading-bot-15min-BTC | WebSocket handling, execution | P1 |
| Discountry Bot | https://github.com/discountry/polymarket-trading-bot | Clean Python structure | P1 |
| Kalshi Arbitrage | https://github.com/CarlosIbCu/polymarket-kalshi-btc-arbitrage-bot | Cross-platform patterns | P1 |

**TIER 3: MARKET MAKING REFERENCE — Clone for learning**

| Repository | URL | Purpose | Priority |
|------------|-----|---------|----------|
| poly-maker | https://github.com/warproxxx/poly-maker | MM bot (author says unprofitable now) | P2 |
| MM Bot | https://github.com/lorine93s/polymarket-market-maker-bot | Production MM architecture | P2 |
| Automated MM | https://github.com/terrytrl100/polymarket-automated-mm | Google Sheets config pattern | P2 |

### Twitter/X Knowledge Sources

These authors have published detailed articles on Polymarket trading:

| Author | Handle | Topics |
|--------|--------|--------|
| Roan | @RohOnChain | Frank-Wolfe algorithms, Kelly Criterion, gabagool22 analysis |
| GemChange | @gemchange_ltd | Trading infrastructure, market microstructure |
| SolSt1ne | @SolSt1ne | Bot development patterns |

**ACTION:** Search for and extract key insights from their articles, particularly:
- Mathematical frameworks (Frank-Wolfe, Bregman projections)
- Position sizing (Kelly Criterion parameters)
- Warnings about what doesn't work
- Infrastructure recommendations

### Official Documentation

| Resource | URL | Purpose |
|----------|-----|---------|
| Polymarket Docs | https://docs.polymarket.com | API documentation |
| Polymarket CLOB | https://docs.polymarket.com/#clob-api | Order book API |
| Binance API | https://binance-docs.github.io/apidocs/ | Exchange data |
| Binance Futures | https://binance-docs.github.io/apidocs/futures/en/ | Derivatives data |

---

## PHASE 0: KNOWLEDGE EXTRACTION

**Duration:** 1-2 days  
**Objective:** Systematically extract knowledge from all resources before writing any trading code.

### 0.1 Repository Cloning

```bash
# Create project structure
mkdir -p ~/polymarket-alpha/{resources,papers,config,data/{raw,processed,features},notebooks,src/{data,features,strategies,backtest,execution,monitoring,utils},tests,reports,docs}

# Clone Tier 1 repositories
cd ~/polymarket-alpha/resources
git clone https://github.com/Polymarket/agents.git polymarket-agents
git clone https://github.com/warproxxx/poly_data.git poly_data
git clone https://github.com/ent0n29/polybot.git polybot

# Clone Tier 2 repositories
git clone https://github.com/solyassa/Polymarket-trading-bot-15min-BTC.git btc-15min-bot
git clone https://github.com/discountry/polymarket-trading-bot.git discountry-bot
git clone https://github.com/CarlosIbCu/polymarket-kalshi-btc-arbitrage-bot.git kalshi-arb

# Clone Tier 3 repositories
git clone https://github.com/warproxxx/poly-maker.git poly-maker
git clone https://github.com/lorine93s/polymarket-market-maker-bot.git mm-bot
git clone https://github.com/terrytrl100/polymarket-automated-mm.git automated-mm
```

### 0.2 Academic Paper Analysis

Download and analyze the arXiv paper. Create `reports/paper_analysis.md` documenting:

1. **Market Structure Findings:**
   - How many markets analyzed?
   - Distribution of outcomes (UP vs DOWN frequency)
   - Where do mispricings occur most often?
   - Time patterns in arbitrage opportunities

2. **Arbitrage Taxonomy:**
   - Market Rebalancing Arbitrage: Definition, frequency, average profit
   - Combinatorial Arbitrage: Definition, complexity, profit potential
   - Which type extracted more profit?

3. **Algorithm Details:**
   - Frank-Wolfe optimization: When and why used
   - Bregman projection: Mathematical formulation
   - Computational complexity considerations

4. **Empirical Results:**
   - Total profit extracted: $40M
   - Number of arbitrageurs
   - Profit distribution (top traders vs rest)
   - Trade frequency and sizing patterns

5. **Implications for Our Strategy:**
   - What inefficiencies remain for directional prediction?
   - How competitive is the landscape?
   - What transaction costs are implied?

### 0.3 Repository Analysis

For EACH cloned repository, create a summary in `reports/repo_analysis/[repo_name].md`:

**Template:**
```markdown
# Repository Analysis: [repo_name]

## Overview
- Purpose: 
- Language: 
- Last updated: 
- Stars/Activity: 

## Architecture
- Project structure:
- Key modules:
- Data flow:

## API Patterns
- Polymarket connection method:
- Endpoints used:
- WebSocket vs REST:
- Authentication:

## Data Handling
- Data sources:
- Storage format:
- Schema:

## Strategy Logic
- Trading strategy implemented:
- Entry conditions:
- Exit conditions:
- Position sizing:
- Edge claimed:

## Code Quality
- Test coverage:
- Documentation:
- Error handling:

## Lessons Learned
- README warnings:
- GitHub issues (common problems):
- What author says doesn't work:

## Reusable Components
- Code we can adapt:
- Patterns to follow:
- Patterns to avoid:
```

### 0.4 Data Source Inventory

After studying repos, document ALL available data sources in `reports/data_sources.md`:

| Data | Source | Access Method | Historical Depth | Rate Limits | Cost |
|------|--------|---------------|------------------|-------------|------|
| Polymarket trades | Goldsky subgraph | poly_data scraper | 2+ years | Free | $0 |
| Polymarket markets | Gamma API | REST | All time | 15,000/10s | $0 |
| Polymarket prices | CLOB API | REST/WebSocket | Limited for resolved | 15,000/10s | $0 |
| Polymarket order book | CLOB WebSocket | WebSocket | Real-time only | Unlimited | $0 |
| BTC OHLCV | Binance API | REST | Years | 1200/min | $0 |
| BTC order book | Binance WebSocket | WebSocket | Real-time only | Unlimited | $0 |
| BTC funding rate | Binance Futures | REST | 1+ year | 2400/min | $0 |
| BTC open interest | Binance Futures | REST | Months | 2400/min | $0 |
| BTC long/short ratio | Binance Futures | REST | Months | 2400/min | $0 |

### 0.5 API Pattern Documentation

Create `docs/api_patterns.md` documenting:

1. **Polymarket CLOB API:**
   - Authentication requirements
   - Order placement flow
   - WebSocket subscription format
   - Rate limiting behavior

2. **Polymarket Gamma API:**
   - Market discovery endpoints
   - Market metadata format
   - Resolution data

3. **Binance API:**
   - Historical data endpoints
   - WebSocket streams
   - Rate limit handling

### 0.6 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Paper analysis | `reports/paper_analysis.md` | Key findings from academic paper |
| Repo analyses | `reports/repo_analysis/*.md` | Analysis of each cloned repo |
| Data sources | `reports/data_sources.md` | Inventory of all data sources |
| API patterns | `docs/api_patterns.md` | API usage documentation |
| Knowledge summary | `reports/phase_0_summary.md` | Key learnings and implications |

### 0.7 Gate Criteria

- [ ] All Tier 1 and Tier 2 repos cloned successfully
- [ ] Paper analysis complete with all sections
- [ ] At least 6 repo analyses completed
- [ ] Data sources inventory complete
- [ ] API patterns documented
- [ ] No critical blockers identified

---

## PHASE 1: DATA INFRASTRUCTURE

**Duration:** 1 week  
**Objective:** Collect and validate all historical data needed for backtesting.

### 1.1 Historical Polymarket Data

Use `poly_data` to collect historical Polymarket data:

```bash
cd ~/polymarket-alpha/resources/poly_data
pip install -r requirements.txt
python scrape.py
```

**Expected outputs:**
- `markets.csv` — All market metadata (~100-200 MB)
- `orderFilled.csv` — Historical order fills (potentially 70+ GB)
- `trades.csv` — Trade history (potentially 30+ GB)

**Processing tasks:**
1. Filter to crypto markets only (BTC, ETH, SOL, XRP)
2. Filter to market types: 15-min, 1-hour, daily brackets
3. Extract relevant fields
4. Convert to efficient format (Parquet)

Create `src/data/polymarket_processor.py`:
```python
"""
Process raw poly_data output into clean, filtered datasets.

Filters:
- Asset: BTC, ETH, SOL, XRP
- Market type: 15-min, 1-hour, daily bracket
- Date range: All available

Outputs:
- data/processed/polymarket/markets.parquet
- data/processed/polymarket/trades.parquet
- data/processed/polymarket/order_fills.parquet
"""
```

### 1.2 Historical Binance Data

Create `src/data/binance_collector.py`:

```python
"""
Collect historical Binance data for backtesting.

Data to collect:
1. BTC/USDT 1-minute OHLCV (6+ months)
2. BTC/USDT funding rate history
3. BTC/USDT open interest history
4. BTC/USDT long/short ratio

Store in: data/raw/binance/
Output format: Parquet, partitioned by date
"""
```

**Binance API endpoints:**
```
# Klines (OHLCV)
GET /api/v3/klines?symbol=BTCUSDT&interval=1m&limit=1000

# Funding rate
GET /fapi/v1/fundingRate?symbol=BTCUSDT&limit=1000

# Open interest history
GET /futures/data/openInterestHist?symbol=BTCUSDT&period=5m&limit=500

# Long/short ratio
GET /futures/data/globalLongShortAccountRatio?symbol=BTCUSDT&period=5m&limit=500
```

### 1.3 Data Storage Schema

Create `docs/data_schema.md` defining:

**Polymarket Markets:**
```
market_id: string (primary key)
question: string
asset: string (BTC, ETH, SOL, XRP)
market_type: string (15min, 1hour, daily)
start_time: timestamp
end_time: timestamp
resolution_time: timestamp
outcome: string (UP, DOWN, YES, NO)
resolution_price: float
strike_price: float (for bracket markets)
```

**Polymarket Trades:**
```
trade_id: string (primary key)
market_id: string (foreign key)
timestamp: timestamp
side: string (BUY, SELL)
outcome: string (UP, DOWN, YES, NO)
price: float
size: float
maker_address: string
taker_address: string
```

**Binance OHLCV:**
```
timestamp: timestamp (primary key)
open: float
high: float
low: float
close: float
volume: float
quote_volume: float
num_trades: int
```

### 1.4 Data Alignment

Create `src/data/data_aligner.py`:

```python
"""
Align Polymarket and Binance data to common timestamps.

Critical considerations:
1. All timestamps must be UTC
2. Polymarket 15-min markets have specific open/close times
3. Binance data must be aligned to Polymarket windows
4. Handle timezone edge cases

Output:
- data/processed/aligned/btc_15min_aligned.parquet
- data/processed/aligned/btc_1hour_aligned.parquet
- etc.
"""
```

**Alignment questions to resolve:**
1. Exactly when does each 15-min market open/close?
2. What price source does Polymarket use for resolution?
3. Is there a delay between close time and resolution?
4. How to handle markets that span exchange maintenance windows?

### 1.5 Data Validation

Create `src/data/data_validator.py`:

```python
"""
Validate data quality before any analysis.

Checks:
1. No missing timestamps (or document gaps)
2. No duplicate records
3. Prices within reasonable bounds
4. Timestamps are UTC-aligned
5. Polymarket resolutions match actual BTC prices
6. Sufficient data volume for analysis

Output:
- reports/data_quality.md
- data/processed/validation_results.json
"""
```

**Validation metrics:**
| Metric | Acceptable | Action if Failed |
|--------|------------|------------------|
| Missing timestamp % | < 1% | Document gaps |
| Duplicate records | 0 | Remove duplicates |
| Price outliers | < 0.1% | Flag and investigate |
| Timestamp misalignment | 0 | Fix alignment |
| Resolution mismatches | < 1% | Investigate |

### 1.6 Database Setup

Create `src/data/database.py`:

```python
"""
Database utilities using DuckDB.

DuckDB chosen because:
- Zero configuration
- Handles billions of rows
- Native Parquet support
- SQL interface
- No separate server needed

Schema:
- markets table
- trades table
- binance_ohlcv table
- binance_funding table
- features table (populated later)
"""
```

### 1.7 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Polymarket raw data | `data/raw/polymarket/` | From poly_data |
| Binance raw data | `data/raw/binance/` | Historical OHLCV, funding |
| Processed Polymarket | `data/processed/polymarket/` | Filtered, clean Parquet |
| Processed Binance | `data/processed/binance/` | Clean Parquet |
| Aligned data | `data/processed/aligned/` | Timestamp-aligned datasets |
| Data collector code | `src/data/*.py` | All collection/processing code |
| Data quality report | `reports/data_quality.md` | Validation results |
| Data schema docs | `docs/data_schema.md` | Schema documentation |

### 1.8 Gate Criteria

- [ ] Polymarket historical data collected (minimum 6 months)
- [ ] Binance historical data collected (minimum 6 months)
- [ ] Data aligned to common timestamps
- [ ] Missing data < 1%
- [ ] No duplicate records
- [ ] Price validation passed
- [ ] Resolution matching verified (>99% accuracy)
- [ ] All data in Parquet format
- [ ] DuckDB database operational

---

## PHASE 2: EXPLORATORY DATA ANALYSIS

**Duration:** 1 week  
**Objective:** Understand market microstructure, validate academic findings, generate strategy hypotheses.

### 2.1 Reproduce Academic Paper Findings

Using our data, verify findings from "Unravelling the Probabilistic Forest":

Create `notebooks/02_01_paper_reproduction.ipynb`:

1. **Arbitrage opportunity frequency:**
   - How often does YES + NO < $1.00?
   - Distribution of arbitrage spreads
   - Compare to paper's findings

2. **Profit extraction patterns:**
   - Identify trades that look like arbitrage
   - Estimate profit extracted in our data
   - Compare to paper's $40M figure

3. **Market structure validation:**
   - Number of markets over time
   - Trading volume distribution
   - Participant concentration

**If findings diverge significantly:** Document and investigate before proceeding.

### 2.2 15-Minute Market Analysis

Create `notebooks/02_02_15min_analysis.ipynb`:

**Questions to answer:**

1. **Market structure:**
   - How many 15-min BTC markets per day?
   - What hours are most active?
   - How does volume vary by time of day?

2. **Liquidity analysis:**
   - What's the typical bid-ask spread?
   - How does spread vary by time-to-expiration?
   - How does depth vary?

3. **Outcome analysis:**
   - What % resolve UP vs DOWN?
   - Any time-of-day patterns?
   - Any day-of-week patterns?
   - Serial correlation in outcomes?

4. **Pricing efficiency:**
   - How often does the "favorite" win?
   - Calibration plot: P(UP) implied vs actual win rate
   - Where are markets most/least efficient?

5. **Price dynamics:**
   - How do UP/DOWN prices evolve through the 15-min window?
   - When is most trading activity?
   - Mean reversion vs momentum within window?

### 2.3 Lead-Lag Analysis

Create `notebooks/02_03_lead_lag_analysis.ipynb`:

**Core hypothesis:** Binance price movements LEAD Polymarket price movements.

**Analysis:**

1. **Cross-correlation analysis:**
   - Compute correlation at lags: 0s, 1s, 5s, 15s, 30s, 1m, 5m
   - Identify optimal prediction lag
   - Statistical significance of lead-lag relationship

2. **Conditional analysis:**
   - Does lag vary by time of day?
   - Does lag vary by volatility regime?
   - Does lag vary by liquidity?
   - Does lag vary by market size?

3. **Granger causality test:**
   - Does Binance Granger-cause Polymarket?
   - Control for confounders

4. **Information transfer:**
   - Transfer entropy analysis
   - Direction and magnitude of information flow

### 2.4 Volatility and Regime Analysis

Create `notebooks/02_04_volatility_regimes.ipynb`:

1. **Volatility measurement:**
   - Realized volatility (various windows)
   - Parkinson volatility
   - Garman-Klass volatility

2. **Regime identification:**
   - Classify periods: Low / Medium / High volatility
   - Use Hidden Markov Model or threshold-based
   - Visualize regime transitions

3. **Regime characteristics:**
   - Market behavior in each regime
   - Outcome distribution by regime
   - Pricing efficiency by regime

### 2.5 Visualizations Required

| Visualization | Purpose | File |
|---------------|---------|------|
| Price lag cross-correlogram | Show Binance → Polymarket lead | `reports/figures/cross_correlation.png` |
| Liquidity heatmap | Time-to-expiration vs time-of-day | `reports/figures/liquidity_heatmap.png` |
| Calibration plot | Implied prob vs actual win rate | `reports/figures/calibration.png` |
| Outcome distribution | UP vs DOWN frequency | `reports/figures/outcomes.png` |
| Volatility regimes | Regime classification over time | `reports/figures/regimes.png` |
| Spread evolution | Spread vs time-to-expiration | `reports/figures/spread_evolution.png` |
| Volume intraday | Trading volume by hour | `reports/figures/volume_intraday.png` |

### 2.6 Hypothesis Generation

Based on EDA findings, document at least 10 testable hypotheses in `reports/hypotheses.md`:

**Template:**
```markdown
## Hypothesis H[N]: [Name]

### Statement
[Clear, testable statement]

### Rationale
[Why we believe this might be true based on EDA]

### Entry Signal
[Specific conditions to enter trade]

### Exit Signal
[How/when to exit]

### Expected Edge
[Rough estimate of expected profit per trade]

### EDA Evidence
[What EDA findings support this]

### Risks
[What could make this fail]
```

### 2.7 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Paper reproduction | `notebooks/02_01_paper_reproduction.ipynb` | Verify academic findings |
| 15-min analysis | `notebooks/02_02_15min_analysis.ipynb` | Market structure analysis |
| Lead-lag analysis | `notebooks/02_03_lead_lag_analysis.ipynb` | Binance → Polymarket relationship |
| Volatility analysis | `notebooks/02_04_volatility_regimes.ipynb` | Regime identification |
| Visualizations | `reports/figures/*.png` | All required plots |
| EDA report | `reports/eda_findings.md` | Summary of all findings |
| Hypotheses | `reports/hypotheses.md` | At least 10 testable hypotheses |

### 2.8 Gate Criteria

- [ ] Academic paper findings reproduced or divergence explained
- [ ] Lead-lag relationship quantified with statistical significance
- [ ] Volatility regimes identified
- [ ] Calibration analysis complete
- [ ] All required visualizations produced
- [ ] At least 10 hypotheses documented
- [ ] EDA report complete with 10+ key observations

---

## PHASE 3: FEATURE ENGINEERING

**Duration:** 1 week  
**Objective:** Create predictive features with proper validation.

### 3.1 Feature Categories

**Category 1: Binance Price Features**

| Feature | Description | Window |
|---------|-------------|--------|
| return_Xs | Log return over X seconds | 1s, 5s, 15s, 30s, 1m, 5m |
| volatility_Xm | Realized volatility | 1m, 5m, 15m, 1h |
| rsi_Xm | Relative Strength Index | 5m, 15m |
| momentum_Xm | Price momentum | 1m, 5m, 15m |
| acceleration | Rate of change of momentum | 1m |
| vwap_deviation | Distance from VWAP | 15m, 1h |
| bollinger_position | Position within Bollinger bands | 20-period |

**Category 2: Binance Order Book Features**

| Feature | Description |
|---------|-------------|
| bid_ask_spread | Current spread |
| book_imbalance | (bid_vol - ask_vol) / (bid_vol + ask_vol) |
| book_depth_N | Volume within N bps of mid |
| book_slope | Price impact per unit volume |
| trade_imbalance | Recent buy volume / sell volume |

**Category 3: Binance Derivatives Features**

| Feature | Description |
|---------|-------------|
| funding_rate | Current funding rate |
| funding_rate_change | Change in funding rate |
| open_interest | Current OI |
| oi_change | Change in OI |
| long_short_ratio | Long/short account ratio |
| liquidations | Recent liquidation volume |

**Category 4: Polymarket Features**

| Feature | Description |
|---------|-------------|
| up_price | Current UP price |
| down_price | Current DOWN price |
| implied_prob_up | UP price as probability |
| spread_to_fair | (up_price + down_price) - 1.0 |
| time_to_expiry | Seconds until market closes |
| poly_momentum | Price change in last N seconds |
| poly_volume | Recent trading volume |

**Category 5: Cross Features**

| Feature | Description |
|---------|-------------|
| binance_poly_divergence | Binance momentum vs Polymarket price |
| regime_indicator | Current volatility regime (0, 1, 2) |
| hour_of_day | Cyclical encoding of hour |
| day_of_week | Cyclical encoding of day |

### 3.2 Feature Implementation

Create `src/features/feature_builder.py`:

```python
"""
Build feature matrix with proper point-in-time correctness.

CRITICAL: No lookahead bias. Every feature must be computable 
BEFORE the trading decision is made.

For each feature, document:
- Exact timestamp when feature becomes available
- Any processing delay
- Data required to compute

Output:
- data/features/feature_matrix.parquet
- docs/feature_spec.yaml
"""
```

Create `docs/feature_spec.yaml`:
```yaml
features:
  return_1m:
    description: "1-minute log return"
    type: float
    source: binance_ohlcv
    computation: "log(close_t / close_t-1)"
    availability_lag_ms: 0
    lookback_periods: 1
    
  book_imbalance:
    description: "Order book imbalance"
    type: float
    source: binance_orderbook
    computation: "(bid_vol - ask_vol) / (bid_vol + ask_vol)"
    availability_lag_ms: 100
    lookback_periods: 0
    
  # ... all features documented
```

### 3.3 Feature Validation

Create `src/features/feature_validator.py`:

```python
"""
Validate all features before use in modeling.

Checks:
1. Stationarity (ADF test) - transform if needed
2. Missing values - document and impute strategy
3. Outliers - winsorize or document
4. Lookahead bias - verify computation timing
5. Multicollinearity (VIF) - flag if VIF > 5
6. Predictive power (univariate correlation with target)
"""
```

**Validation report requirements:**

| Check | Acceptable | Action if Failed |
|-------|------------|------------------|
| ADF test p-value | < 0.05 | Difference or transform |
| Missing % | < 5% | Impute or drop |
| VIF | < 5 | Consider dropping |
| Univariate correlation | > 0.01 | Document if lower |

### 3.4 Feature Selection

Create `notebooks/04_feature_selection.ipynb`:

1. **Univariate analysis:**
   - Correlation with target for each feature
   - Rank features by predictive power

2. **Feature importance:**
   - Train simple model (Random Forest)
   - Extract feature importances
   - SHAP values analysis

3. **Redundancy analysis:**
   - Correlation matrix of features
   - Identify highly correlated pairs
   - Select or combine redundant features

4. **Final feature set:**
   - Document selected features
   - Justify inclusion/exclusion decisions

### 3.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Feature builder | `src/features/feature_builder.py` | Feature computation code |
| Feature validator | `src/features/feature_validator.py` | Validation code |
| Feature matrix | `data/features/feature_matrix.parquet` | Computed features |
| Feature spec | `docs/feature_spec.yaml` | Feature documentation |
| Validation report | `reports/feature_validation.md` | Validation results |
| Selection notebook | `notebooks/04_feature_selection.ipynb` | Feature selection analysis |
| Feature report | `reports/feature_analysis.md` | Summary of feature work |

### 3.6 Gate Criteria

- [ ] All planned features implemented
- [ ] Stationarity validated (transform non-stationary features)
- [ ] No lookahead bias (verified with timing analysis)
- [ ] Multicollinearity addressed (VIF < 5)
- [ ] Feature matrix complete with no critical missing data
- [ ] Feature importance analysis complete
- [ ] Final feature set selected and documented

---

## PHASE 4: STRATEGY DEVELOPMENT

**Duration:** 1 week  
**Objective:** Implement and initially test multiple strategy hypotheses.

### 4.1 Strategy Interface

Create `src/strategies/base.py`:

```python
"""
Base class for all trading strategies.

Every strategy must implement:
- generate_signal(features) -> Signal
- get_position_size(signal, capital) -> float
- get_parameters() -> dict

Signal class:
- direction: "UP" | "DOWN" | "NONE"
- confidence: float [0, 1]
- metadata: dict
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class Signal:
    direction: str  # "UP", "DOWN", "NONE"
    confidence: float  # 0 to 1
    metadata: Dict[str, Any]

class BaseStrategy(ABC):
    @abstractmethod
    def generate_signal(self, features: dict) -> Signal:
        pass
    
    @abstractmethod
    def get_position_size(self, signal: Signal, capital: float) -> float:
        pass
    
    @abstractmethod
    def get_parameters(self) -> dict:
        pass
```

### 4.2 Baseline Strategies

**Strategy 1: Random Baseline**

Create `src/strategies/random_baseline.py`:

```python
"""
Random strategy for baseline comparison.
Should produce ~0 expected value minus fees.
Used as sanity check.
"""
```

**Strategy 2: Always Favorite**

Create `src/strategies/always_favorite.py`:

```python
"""
Always bet on the market favorite (higher-priced side).
Expected value = -fees if markets are efficient.
"""
```

**Strategy 3: Simple Momentum**

Create `src/strategies/momentum.py`:

```python
"""
If BTC moved >X% in last Y seconds on Binance, bet on continuation.

Parameters:
- threshold_pct: Minimum move to trigger (e.g., 0.1%)
- lookback_seconds: How far back to look (e.g., 60s)
- min_confidence: Minimum signal strength to trade
"""
```

**Strategy 4: Mean Reversion**

Create `src/strategies/mean_reversion.py`:

```python
"""
If BTC moved >X% in last Y minutes, bet on reversal.

Parameters:
- threshold_pct: Minimum move to trigger (e.g., 0.5%)
- lookback_minutes: How far back to look (e.g., 5m)
- min_confidence: Minimum signal strength to trade
"""
```

**Strategy 5: Order Flow**

Create `src/strategies/order_flow.py`:

```python
"""
Trade based on Binance order book imbalance.

Parameters:
- imbalance_threshold: Minimum imbalance ratio (e.g., 2.0)
- depth_levels: How many levels to consider
- min_confidence: Minimum signal strength to trade
"""
```

**Strategy 6: Funding Rate**

Create `src/strategies/funding_rate.py`:

```python
"""
Trade based on Binance funding rate extremes.

High positive funding -> Market overleveraged long -> Expect DOWN
High negative funding -> Market overleveraged short -> Expect UP

Parameters:
- funding_threshold: Minimum absolute funding rate
- direction: "contrarian" or "momentum"
"""
```

### 4.3 ML Strategy

Create `src/strategies/ml_classifier.py`:

```python
"""
ML-based probability prediction.

Model: LightGBM Binary Classifier
Target: 1 if UP wins, 0 if DOWN wins
Features: All engineered features

Trading rule:
- If P(UP) > threshold and UP_price < P(UP) - min_edge: Buy UP
- If P(DOWN) > threshold and DOWN_price < P(DOWN) - min_edge: Buy DOWN
- Else: No trade

Parameters:
- probability_threshold: Minimum model confidence (e.g., 0.55)
- min_edge: Required edge over market price (e.g., 0.05)
- model_params: LightGBM hyperparameters
"""
```

### 4.4 Position Sizing

Create `src/strategies/position_sizing.py`:

```python
"""
Position sizing methods.

Kelly Criterion:
kelly_fraction = (edge * win_prob) / odds

Where:
- edge = model_prob - market_prob
- win_prob = model_prob
- odds = 1/market_price - 1

Fractional Kelly recommended (0.25 - 0.5) for safety.

Also implement:
- Fixed fraction
- Fixed dollar
- Volatility-adjusted
"""
```

### 4.5 Strategy Comparison Framework

Create `notebooks/05_strategy_comparison.ipynb`:

For each strategy:
1. Run on full dataset (ignoring train/test for initial comparison)
2. Compute basic metrics: win rate, profit factor, trade count
3. Visualize equity curves
4. Identify promising strategies for full backtesting

**This is a QUICK PASS.** Full walk-forward backtesting happens in Phase 5.

### 4.6 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Base strategy | `src/strategies/base.py` | Strategy interface |
| Random baseline | `src/strategies/random_baseline.py` | Sanity check |
| Favorite baseline | `src/strategies/always_favorite.py` | Efficiency check |
| Momentum | `src/strategies/momentum.py` | Trend following |
| Mean reversion | `src/strategies/mean_reversion.py` | Counter-trend |
| Order flow | `src/strategies/order_flow.py` | Microstructure |
| Funding rate | `src/strategies/funding_rate.py` | Derivatives signal |
| ML classifier | `src/strategies/ml_classifier.py` | ML-based prediction |
| Position sizing | `src/strategies/position_sizing.py` | Kelly and variants |
| Comparison notebook | `notebooks/05_strategy_comparison.ipynb` | Initial comparison |
| Strategy report | `reports/strategy_development.md` | Summary |

### 4.7 Gate Criteria

- [ ] At least 2 baseline strategies implemented
- [ ] At least 4 hypothesis-based strategies implemented
- [ ] ML strategy implemented with LightGBM
- [ ] Position sizing implemented (Kelly + alternatives)
- [ ] Initial comparison completed
- [ ] Promising strategies identified for full backtesting

---

## PHASE 5A: BACKTESTING FRAMEWORK

**Duration:** 1 week  
**Objective:** Build a rigorous backtesting engine with proper methodology.

### 5A.1 Backtester Architecture

Create `src/backtest/engine.py`:

```python
"""
Walk-forward backtesting engine.

Key features:
1. Walk-forward validation (NOT simple train/test split)
2. Point-in-time feature computation (no lookahead)
3. Realistic transaction cost model
4. Position limits and capital tracking
5. Comprehensive metrics computation

Walk-forward structure:
[=====Training=====][Test][=====Training=====][Test][...]

Parameters:
- train_window: Training period length (e.g., 7 days)
- test_window: Test period length (e.g., 1 day)  
- retrain_frequency: How often to retrain (e.g., daily)
- min_test_periods: Minimum number of test periods (e.g., 60)
"""
```

### 5A.2 Transaction Cost Model

Create `src/backtest/costs.py`:

```python
"""
Realistic transaction cost modeling.

Cost components:
1. Polymarket winner fee: 2%
2. Spread cost: Use actual historical spreads
3. Market impact: Modeled separately in Phase 5B
4. Slippage: Modeled separately in Phase 5B

For initial backtest, use:
- Base case: 2% fee + historical spread
- Conservative: 2% fee + 1.5x spread
- Pessimistic: 2% fee + 2x spread
"""
```

### 5A.3 Metrics Computation

Create `src/backtest/metrics.py`:

```python
"""
Comprehensive performance metrics.

Return metrics:
- total_return: Total P&L
- annualized_return: Annualized return
- sharpe_ratio: With confidence interval
- sortino_ratio: Downside-adjusted
- calmar_ratio: Return / max drawdown

Risk metrics:
- max_drawdown: Maximum peak-to-trough
- max_drawdown_duration: Longest drawdown
- var_95: Value at Risk (95%)
- var_99: Value at Risk (99%)
- cvar_95: Conditional VaR (95%)

Trade metrics:
- num_trades: Total trades
- win_rate: % of winning trades
- profit_factor: Gross profit / gross loss
- avg_trade_pnl: Average P&L per trade
- avg_winner: Average winning trade
- avg_loser: Average losing trade

Statistical metrics:
- t_statistic: Is mean return > 0?
- p_value: Significance of returns
"""
```

### 5A.4 Validation Methodology

Create `src/backtest/validation.py`:

```python
"""
Statistical validation of backtest results.

Tests:
1. t-test: Is mean return significantly > 0?
2. Bootstrap confidence intervals for Sharpe
3. Monte Carlo: Probability of observed results by chance
4. Comparison to baselines: Beat random, favorite strategies

Deflated Sharpe Ratio:
If testing N strategies/parameters:
- Track all tests performed
- Compute DSR adjustment
- Report adjusted significance
"""
```

### 5A.5 Backtest Execution

Create `notebooks/06_backtest_execution.ipynb`:

For each promising strategy from Phase 4:

1. **Run walk-forward backtest:**
   - Use 7-day train, 1-day test windows
   - Minimum 60 test periods
   - Track all metrics

2. **Compute all metrics:**
   - Return metrics
   - Risk metrics
   - Trade metrics
   - Statistical tests

3. **Sensitivity analysis:**
   - Base/Conservative/Pessimistic costs
   - Strategy must be profitable in Conservative case

4. **Visualizations:**
   - Equity curve
   - Drawdown chart
   - Monthly returns heatmap
   - Trade distribution

### 5A.6 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Backtest engine | `src/backtest/engine.py` | Core backtester |
| Cost model | `src/backtest/costs.py` | Transaction costs |
| Metrics | `src/backtest/metrics.py` | Performance metrics |
| Validation | `src/backtest/validation.py` | Statistical tests |
| Backtest notebook | `notebooks/06_backtest_execution.ipynb` | Run backtests |
| Backtest results | `reports/backtest_results.md` | Full results |
| Figures | `reports/figures/backtest_*.png` | Visualizations |

### 5A.7 Gate Criteria

- [ ] Walk-forward backtester implemented
- [ ] Transaction costs modeled realistically
- [ ] All metrics computed correctly (verify with manual calculation)
- [ ] At least one strategy has Sharpe > 1.0 (pre-validation)
- [ ] Sensitivity analysis completed
- [ ] Results better than baselines (random, favorite)

---

## PHASE 5B: EXECUTION REALITY MODELING

**Duration:** 3-4 days  
**Objective:** Model realistic execution to ensure backtest assumptions hold.

### 5B.1 Market Impact Model

Create `src/backtest/market_impact.py`:

```python
"""
Model price impact of orders.

Linear impact model:
slippage = λ × (order_size / average_volume)

Square-root impact (more realistic):
slippage = λ × sqrt(order_size / average_volume)

Calibration:
1. For various order sizes, compute avg fill price vs mid
2. Fit impact function
3. Store calibrated parameters
"""
```

**Calibration process:**
1. Extract historical order book snapshots
2. Simulate market orders of various sizes
3. Compute execution price vs mid price
4. Fit impact model parameters
5. Validate on held-out data

### 5B.2 Fill Probability Model

Create `src/backtest/fill_model.py`:

```python
"""
Model probability of limit order fills.

Factors:
- Distance from mid price
- Time in force
- Market volatility
- Order book depth

Use historical data to estimate:
P(fill | distance, volatility, depth, time)
"""
```

### 5B.3 Latency Model

Create `src/backtest/latency.py`:

```python
"""
Model end-to-end latency.

Components:
- Feature computation: 10-50ms
- Model inference: 5-20ms
- Order creation: 5-10ms
- Network to Polymarket: 50-200ms
- Order matching: 10-50ms
Total: 80-330ms

During this time, price can move:
price_at_fill = price_at_signal + (latency × price_velocity)
"""

LATENCY_PARAMS = {
    "feature_computation_ms": (10, 50),  # (min, max)
    "model_inference_ms": (5, 20),
    "order_creation_ms": (5, 10),
    "network_ms": (50, 200),
    "matching_ms": (10, 50),
}
```

### 5B.4 Integration with Backtester

Update `src/backtest/engine.py` to incorporate:
- Market impact in fill price calculation
- Fill probability for limit orders
- Latency in signal-to-execution timing

### 5B.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Market impact | `src/backtest/market_impact.py` | Impact model |
| Fill model | `src/backtest/fill_model.py` | Fill probability |
| Latency model | `src/backtest/latency.py` | Latency simulation |
| Calibration notebook | `notebooks/06b_execution_calibration.ipynb` | Calibrate models |
| Execution report | `reports/execution_model.md` | Model documentation |

### 5B.6 Gate Criteria

- [ ] Market impact model calibrated from real data
- [ ] Fill probability model implemented
- [ ] Latency model parameterized
- [ ] Backtester updated to use execution models
- [ ] Re-run backtest with realistic execution — still profitable?

---

## PHASE 5C: CAPACITY ANALYSIS

**Duration:** 2-3 days  
**Objective:** Determine how much capital the strategy can absorb.

### 5C.1 Capacity Estimation

Create `src/backtest/capacity.py`:

```python
"""
Estimate strategy capacity.

For each market:
1. Measure average daily volume
2. Assume participation rate (e.g., 1-5%)
3. Compute max position size

Overall capacity:
- Sum of individual market capacities
- Adjusted for correlation/overlap
"""
```

### 5C.2 Capacity Analysis

Create `notebooks/06c_capacity_analysis.ipynb`:

Answer these questions:
1. With current strategy, how many trades per day?
2. At $1K capital, what's the utilization rate?
3. At $10K capital, would we hit capacity?
4. At what capital level does strategy break down?
5. How does capacity vary by market type (15-min vs 1-hr)?

### 5C.3 Crowding Analysis

Estimate impact if others run similar strategies:
- How would fills be affected?
- How would spreads change?
- What's the "half-life" of this edge?

### 5C.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Capacity module | `src/backtest/capacity.py` | Capacity estimation |
| Analysis notebook | `notebooks/06c_capacity_analysis.ipynb` | Capacity analysis |
| Capacity report | `reports/capacity_analysis.md` | Findings |

### 5C.5 Gate Criteria

- [ ] Per-market capacity estimated
- [ ] Overall strategy capacity computed
- [ ] Crowding risk assessed
- [ ] Strategy still viable at target capital level ($1K)

---

## PHASE 5D: RISK ANALYTICS

**Duration:** 3-4 days  
**Objective:** Comprehensive risk analysis.

### 5D.1 Risk Metrics Implementation

Create `src/backtest/risk_metrics.py`:

```python
"""
Comprehensive risk metrics.

Value at Risk (VaR):
- Historical VaR (percentile of returns)
- Parametric VaR (assuming distribution)
- Monte Carlo VaR (simulated returns)

Conditional VaR (Expected Shortfall):
CVaR_95 = E[Loss | Loss > VaR_95]

Tail Risk:
- Skewness and kurtosis
- Fit heavy-tailed distribution (Student-t)
- Extreme loss probabilities (>3σ, >5σ)
"""
```

### 5D.2 Correlation Analysis

Create `notebooks/06d_correlation_analysis.ipynb`:

Compute correlation of strategy returns with:
- BTC price returns
- BTC volatility
- ETH returns
- S&P 500 (if overlap)
- VIX (if overlap)

**Key question:** Is this alpha or just leveraged beta?

### 5D.3 Factor Exposure Analysis

```python
# Decompose returns
R_strategy = α + β₁×BTC_return + β₂×volatility_change + β₃×momentum_factor + ε

# Test if α is significantly positive
# If α ≈ 0, we're just taking factor risk
```

### 5D.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Risk metrics | `src/backtest/risk_metrics.py` | VaR, CVaR, etc. |
| Correlation notebook | `notebooks/06d_correlation_analysis.ipynb` | Correlation analysis |
| Factor notebook | `notebooks/06d_factor_analysis.ipynb` | Factor exposure |
| Risk report | `reports/risk_analysis.md` | Complete risk analysis |

### 5D.5 Gate Criteria

- [ ] VaR and CVaR computed at 95% and 99%
- [ ] Drawdown analysis complete
- [ ] Correlation with market factors documented
- [ ] Factor exposure decomposition complete
- [ ] Alpha is positive and significant (or strategy rejected)

---

## PHASE 5E: STRESS TESTING

**Duration:** 2-3 days  
**Objective:** Test strategy under extreme conditions.

### 5E.1 Historical Stress Scenarios

Create `src/backtest/stress_test.py`:

```python
"""
Stress testing framework.

Historical scenarios to replay:
- COVID Crash (Mar 2020): BTC -50% in days
- FTX Collapse (Nov 2022): Market chaos
- LUNA/UST (May 2022): Stablecoin collapse
- China Ban (May 2021): -55% crash
- ETF Launch (Jan 2024): Massive volatility
- Any available flash crashes

For each scenario:
- Replay strategy
- Compute P&L
- Check if risk limits hit
- Assess survival
"""
```

### 5E.2 Synthetic Stress Tests

Create additional scenarios:
1. **Volatility spike:** 5x normal volatility for 1 week
2. **Liquidity crunch:** Spreads widen 10x
3. **Flash crash:** 20% move in 15 minutes
4. **API outage:** 2 hours of no data/execution
5. **Adversarial:** Someone front-runs signals

### 5E.3 Reverse Stress Test

Ask: "What would it take to lose 50% of capital?"
- How extreme would markets need to be?
- How many consecutive losses?
- Is this scenario plausible?

### 5E.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Stress test framework | `src/backtest/stress_test.py` | Stress testing code |
| Stress test notebook | `notebooks/06e_stress_testing.ipynb` | Run stress tests |
| Stress test report | `reports/stress_test_results.md` | Results |

### 5E.5 Gate Criteria

- [ ] Strategy survives all historical stress scenarios
- [ ] Strategy survives reasonable synthetic scenarios
- [ ] Reverse stress test completed
- [ ] No scenario causes >50% drawdown (or risk accepted)

---

## PHASE 5F: REGIME ANALYSIS

**Duration:** 2-3 days  
**Objective:** Understand performance across market regimes.

### 5F.1 Regime Classification

Create `src/backtest/regime.py`:

```python
"""
Classify market regimes.

Volatility regimes:
- Low: Bottom tercile of realized vol
- Medium: Middle tercile
- High: Top tercile

Trend regimes:
- Trending: ADX > 25
- Ranging: ADX < 20
- Transitioning: 20-25

Market direction:
- Bull: Price > 50-day MA
- Bear: Price < 50-day MA
"""
```

### 5F.2 Per-Regime Performance

Create `notebooks/06f_regime_analysis.ipynb`:

For each regime combination:
- Sharpe ratio
- Win rate
- Number of trades
- Average P&L

**Red flags:**
- Strategy only works in one regime
- Performance varies wildly across regimes
- Poor performance during transitions

### 5F.3 Regime-Conditional Sizing

Consider implementing:
- Reduce size in high-volatility regime
- Reduce size in low-liquidity regime
- Pause in unfamiliar regime

### 5F.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Regime module | `src/backtest/regime.py` | Regime classification |
| Regime notebook | `notebooks/06f_regime_analysis.ipynb` | Analysis |
| Regime report | `reports/regime_analysis.md` | Results |

### 5F.5 Gate Criteria

- [ ] Regimes identified and validated
- [ ] Per-regime performance computed
- [ ] Strategy profitable in >1 regime
- [ ] Performance during transitions acceptable
- [ ] Regime-conditional sizing considered

---

## PHASE 6A: STATISTICAL VALIDATION

**Duration:** 3-4 days  
**Objective:** Rigorous statistical validation of results.

### 6A.1 Multiple Testing Correction

Create `src/backtest/multiple_testing.py`:

```python
"""
Correct for multiple hypothesis testing.

Track all strategies and parameters tested.
Apply corrections:
- Bonferroni: p_threshold = 0.05 / N
- Holm-Bonferroni: Step-down procedure
- Benjamini-Hochberg: FDR control
- Deflated Sharpe Ratio: Bailey & Lopez de Prado method

Report both raw and adjusted p-values.
"""
```

### 6A.2 Robustness Checks

Create `notebooks/07_statistical_validation.ipynb`:

1. **Time robustness:**
   - Is strategy profitable in each month?
   - In each week?
   - Any single period driving returns?

2. **Parameter robustness:**
   - Vary each parameter ±20%
   - Strategy still profitable?
   - Identify sensitive parameters

3. **Data robustness:**
   - Remove random 10% of trades
   - Results still hold?

### 6A.3 Comparison to Benchmarks

Statistical tests comparing to:
- Random strategy (should beat easily)
- Always favorite (should beat)
- Buy-and-hold BTC (different risk profile, but compare Sharpe)

### 6A.4 Final Statistical Summary

Create `reports/validation_report.md`:

```markdown
# Statistical Validation Report

## Summary
- Best strategy: [name]
- Out-of-sample Sharpe: [X.XX] (95% CI: [X.XX, X.XX])
- p-value (raw): [X.XXX]
- p-value (adjusted): [X.XXX]
- Number of tests performed: [N]

## Gate Criteria
- [ ] Sharpe > 1.5: [PASS/FAIL]
- [ ] p < 0.05 (adjusted): [PASS/FAIL]
- [ ] Profitable in >70% of periods: [PASS/FAIL]
- [ ] Max drawdown < 30%: [PASS/FAIL]

## Recommendation
[GO / NO-GO for paper trading]
```

### 6A.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Multiple testing | `src/backtest/multiple_testing.py` | Correction methods |
| Validation notebook | `notebooks/07_statistical_validation.ipynb` | Analysis |
| Validation report | `reports/validation_report.md` | Final validation |

### 6A.6 Gate Criteria

**ALL must pass to proceed:**
- [ ] Out-of-sample Sharpe > 1.5
- [ ] p < 0.05 after multiple testing correction
- [ ] Profitable in >70% of sub-periods
- [ ] Max drawdown < 30%
- [ ] Beats all baseline strategies significantly

**If any gate fails:** STOP. Report to human. Do not proceed to paper trading.

---

## PHASE 6B: OPERATIONAL RISK ANALYSIS

**Duration:** 2-3 days  
**Objective:** Identify and mitigate operational risks.

### 6B.1 Dependency Mapping

Create `docs/operational_risk.md`:

| Dependency | Failure Mode | Impact | Probability | Mitigation |
|------------|--------------|--------|-------------|------------|
| Binance API | Rate limit | No signals | Medium | Backoff, caching |
| Binance API | Down | No signals | Low | Alert, pause |
| Polymarket CLOB | Down | No trading | Low | Graceful shutdown |
| Polymarket resolution | Bug | Position stuck | Very Low | Manual monitor |
| Internet | Outage | Everything | Low | Mobile backup |
| Server | Crash | Everything | Low | Auto-restart |
| Code | Bug | Bad trades | Medium | Testing, kill switch |

### 6B.2 Counterparty Risk

Document platform-specific risks:
- Smart contract bugs
- Oracle manipulation
- Polygon network issues
- Regulatory action

**Guideline:** Never risk more than you can afford to lose to platform risk.

### 6B.3 Kill Switch Specification

Create `src/execution/kill_switch.py`:

```python
"""
Automatic shutdown conditions.

KILL_CONDITIONS = {
    "daily_drawdown_pct": 10,      # Stop if down 10% today
    "weekly_drawdown_pct": 20,     # Stop if down 20% this week
    "consecutive_losses": 10,      # Stop after 10 losses in a row
    "max_position_pct": 50,        # Never >50% in one market
    "api_error_rate": 0.1,         # Stop if >10% API calls failing
    "latency_spike_ms": 1000,      # Stop if latency >1 second
}

Implement check_kill_conditions() called before every trade.
"""
```

### 6B.4 Disaster Recovery Plan

Document in `docs/disaster_recovery.md`:
1. What if primary system fails?
2. How to recover?
3. What positions would be stuck?
4. Emergency contacts/procedures

### 6B.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Operational risk doc | `docs/operational_risk.md` | Risk documentation |
| Kill switch | `src/execution/kill_switch.py` | Auto-shutdown |
| Disaster recovery | `docs/disaster_recovery.md` | Recovery plan |

### 6B.6 Gate Criteria

- [ ] All dependencies mapped
- [ ] Mitigation for each risk documented
- [ ] Kill switch implemented
- [ ] Disaster recovery plan documented

---

## PHASE 7A: PAPER TRADING

**Duration:** 2+ weeks  
**Objective:** Validate strategy on live data without real money.

### 7A.1 Paper Trading System

Create `src/execution/paper_trader.py`:

```python
"""
Paper trading system.

1. Connect to live data feeds (Binance, Polymarket)
2. Run strategy on live data
3. Generate signals
4. Log hypothetical trades (do NOT execute)
5. Track hypothetical P&L
6. Compare to backtest expectations
"""
```

### 7A.2 Execution

Run paper trading for minimum 2 weeks:
- Log all signals
- Log all hypothetical trades
- Log all market conditions
- Daily P&L tracking

### 7A.3 Comparison to Backtest

After 2 weeks, analyze:
- Does live signal frequency match backtest?
- Do prices at signal time match expectations?
- Is actual spread consistent with historical?
- Any execution issues not modeled?

Create `notebooks/08_paper_trading_analysis.ipynb`:
- Compare paper trading Sharpe to backtest Sharpe
- Should be within 1σ of backtest
- Document any divergences

### 7A.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Paper trader | `src/execution/paper_trader.py` | Paper trading code |
| Paper logs | `data/paper_trading/` | Trade logs |
| Analysis notebook | `notebooks/08_paper_trading_analysis.ipynb` | Analysis |
| Paper trading report | `reports/paper_trading_report.md` | Results |

### 7A.5 Gate Criteria

- [ ] Minimum 2 weeks of paper trading
- [ ] Paper trading Sharpe within 1σ of backtest
- [ ] No systematic execution issues
- [ ] Signal frequency matches expectations
- [ ] No data quality issues discovered

**If gate fails:** Investigate divergence before proceeding.

---

## PHASE 7B: MODEL GOVERNANCE

**Duration:** 2-3 days  
**Objective:** Establish model governance and documentation.

### 7B.1 Model Card

Create `docs/model_card.md`:

```markdown
# Model Card: Polymarket Predictor

## Model Overview
- Type: [e.g., LightGBM Binary Classifier]
- Version: [e.g., 1.0.0]
- Target: P(UP wins)
- Features: [N] features (see feature_spec.yaml)

## Training Data
- Date range: [start] to [end]
- Markets: [N] markets
- Trades: [N] training samples

## Performance Metrics
### Out-of-Sample (Backtest)
- Sharpe: [X.XX]
- Win rate: [XX%]
- Profit factor: [X.XX]

### Paper Trading
- Sharpe: [X.XX]
- Win rate: [XX%]
- Divergence from backtest: [XX%]

## Limitations
- [List known limitations]
- [Conditions where model performs poorly]

## Maintenance
- Retraining frequency: [e.g., weekly]
- Monitoring metrics: [list]
- Review schedule: [e.g., monthly]
```

### 7B.2 Version Control for Models

Set up MLflow or DVC for model versioning:
- Every model artifact versioned
- Training data hash stored
- Reproducible from code + data

### 7B.3 Model Monitoring

Create `src/monitoring/model_monitor.py`:

```python
"""
Monitor model health in production.

Track:
- Feature distribution drift (KS test)
- Prediction distribution drift
- Performance degradation
- Concept drift detection

Alert if drift exceeds threshold.
"""
```

### 7B.4 Audit Trail

Create `src/monitoring/audit_log.py`:

```python
"""
Log every trading decision.

Log format:
{
    "timestamp": "...",
    "market_id": "...",
    "model_version": "...",
    "features": {...},
    "prediction": {...},
    "decision": "...",
    "order": {...},
    "fill": {...},
    "pnl": ...
}
"""
```

### 7B.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Model card | `docs/model_card.md` | Model documentation |
| Model registry | MLflow or DVC setup | Version control |
| Model monitor | `src/monitoring/model_monitor.py` | Drift detection |
| Audit log | `src/monitoring/audit_log.py` | Decision logging |

### 7B.6 Gate Criteria

- [ ] Model card complete
- [ ] Model versioning set up
- [ ] Monitoring framework implemented
- [ ] Audit logging implemented

---

## PHASE 7C: CODE QUALITY & TESTING

**Duration:** 3-4 days  
**Objective:** Ensure production-grade code quality.

### 7C.1 Testing Requirements

| Test Type | Coverage Target | What It Tests |
|-----------|-----------------|---------------|
| Unit tests | 80%+ | Individual functions |
| Integration tests | Key paths | Data → Features → Model → Signal |
| Backtest regression | All strategies | Ensure changes don't break results |
| Smoke tests | Critical paths | System starts and runs |

### 7C.2 Test Implementation

Create tests in `tests/`:

```
tests/
├── test_data/
│   ├── test_binance_collector.py
│   ├── test_polymarket_processor.py
│   └── test_data_validator.py
├── test_features/
│   ├── test_feature_builder.py
│   └── test_feature_validator.py
├── test_strategies/
│   ├── test_base_strategy.py
│   ├── test_ml_classifier.py
│   └── test_position_sizing.py
├── test_backtest/
│   ├── test_engine.py
│   ├── test_costs.py
│   └── test_metrics.py
├── test_execution/
│   ├── test_paper_trader.py
│   └── test_kill_switch.py
└── conftest.py
```

### 7C.3 Critical Test Cases

**Lookahead bias test:**
```python
def test_no_lookahead_bias():
    """
    Shift target variable by 1 period.
    If results improve significantly, there's lookahead bias.
    """
    pass
```

**Transaction cost test:**
```python
def test_transaction_costs_applied():
    """
    Verify costs reduce returns as expected.
    """
    pass
```

**Kill switch test:**
```python
def test_kill_switch_triggers():
    """
    Simulate drawdown, verify shutdown.
    """
    pass
```

### 7C.4 CI/CD Pipeline

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ --cov=src --cov-report=xml
      - name: Check coverage
        run: coverage report --fail-under=80
  
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Lint
        run: |
          pip install ruff mypy
          ruff check src/
          mypy src/
```

### 7C.5 Code Quality Tools

Set up:
- `ruff` for linting
- `mypy` for type checking
- `black` for formatting
- `pre-commit` for hooks

### 7C.6 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Unit tests | `tests/` | Test suite |
| CI config | `.github/workflows/ci.yml` | CI pipeline |
| Pre-commit | `.pre-commit-config.yaml` | Hooks |
| Coverage report | `reports/coverage.html` | Coverage |

### 7C.7 Gate Criteria

- [ ] 80%+ test coverage
- [ ] All tests passing
- [ ] No lint errors
- [ ] Type hints on public functions
- [ ] CI pipeline running

---

## PHASE 8A: LIVE DEPLOYMENT

**Duration:** 4-6 weeks (staged rollout)  
**Objective:** Deploy with real capital.

### 8A.1 Pre-Deployment Checklist

Before deploying, verify ALL prior gates passed:
- [ ] Phase 6A gates (statistical validation)
- [ ] Phase 6B gates (operational risk)
- [ ] Phase 7A gates (paper trading)
- [ ] Phase 7B gates (model governance)
- [ ] Phase 7C gates (code quality)

### 8A.2 Staged Rollout

Create `src/execution/live_trader.py`:

```python
"""
Live trading execution.

Staged rollout:
- Week 1: $50 (5% of capital)
- Week 2: $100 if week 1 profitable
- Week 3: $200 if cumulative profitable
- Week 4-6: Scale to full allocation

Requires:
- All monitoring active
- Kill switches enabled
- Alerting configured
"""
```

### 8A.3 Monitoring Integration

Ensure all monitoring is active:
- Real-time P&L tracking
- Drawdown monitoring
- Kill switch active
- Alerting configured

### 8A.4 Rollback Plan

Document in `docs/rollback_plan.md`:
- Conditions for rollback
- How to pause trading
- How to unwind positions
- Post-mortem process

### 8A.5 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Live trader | `src/execution/live_trader.py` | Live execution |
| Rollback plan | `docs/rollback_plan.md` | Rollback procedures |
| Deployment log | `logs/deployment.log` | Deployment history |

### 8A.6 Gate Criteria

- [ ] All prior phase gates passed
- [ ] Staged rollout plan approved
- [ ] Monitoring active
- [ ] Kill switches tested
- [ ] Rollback plan documented
- [ ] Human approval obtained

---

## PHASE 8B: INVESTMENT MEMO

**Duration:** 2-3 days  
**Objective:** Document strategy for potential investors/reviewers.

### 8B.1 Investment Memo Structure

Create `docs/investment_memo.md`:

```markdown
# Investment Memo: Polymarket Alpha Strategy

## Executive Summary
- Strategy: ML-based directional trading on Polymarket crypto markets
- Edge: Exploit information lag between Binance and Polymarket
- Target Sharpe: 2.0+ (annualized)
- Target Return: 30-50% annually
- Max Drawdown: 20%
- Capacity: $X - $Y

## Investment Thesis
[Why does this edge exist? Economic reasoning.]

## Market Structure
[Description of Polymarket, crypto markets traded, mechanics]

## Strategy Description
[Detailed explanation of signals, entry/exit, position sizing]

## Data & Signals
[Data sources, feature engineering, model architecture]

## Backtest Results
[Summary statistics, equity curve, monthly returns]

## Risk Analysis
### Market Risk
[VaR, drawdown, tail risk]

### Operational Risk
[Dependencies, kill switches, monitoring]

### Model Risk
[Overfitting controls, validation methodology]

## Performance Attribution
[What drives returns, factor exposure, alpha analysis]

## Capacity & Scalability
[How much capital, scaling considerations]

## Team & Infrastructure
[Who operates, what infrastructure]

## Risks & Mitigations
[Complete risk inventory with mitigations]

## Conclusion
[Why this is ready for deployment]

## Appendix
[Detailed tables, additional analysis]
```

### 8B.2 Peer Review

Before deployment:
- Have someone review the memo
- Challenge assumptions
- Try to break the strategy
- Document feedback and responses

### 8B.3 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Investment memo | `docs/investment_memo.md` | Full memo |
| Peer review notes | `docs/peer_review.md` | Review feedback |

---

## PHASE 9: MONITORING DASHBOARD

**Duration:** 3-4 days  
**Objective:** Build real-time monitoring.

### 9.1 Dashboard Components

Create `src/monitoring/dashboard.py`:

**Performance Panel:**
- Today's P&L ($ and %)
- Week/Month/All-time P&L
- Rolling Sharpe (30-day)
- Win rate (rolling)

**Positions Panel:**
- Current open positions
- Pending orders
- Recent fills

**Risk Panel:**
- Current drawdown
- Daily VaR
- Kill switch status

**System Health Panel:**
- API latency
- Error rates
- Last successful trade

### 9.2 Alerting

Create `src/monitoring/alerts.py`:

```python
"""
Alert conditions:
- Drawdown exceeds threshold
- No trades for X hours
- API errors spike
- Feature drift detected
- Unusual market conditions

Channels:
- Email
- Slack
- Telegram (optional)
"""
```

### 9.3 Daily Report

Create `src/monitoring/daily_report.py`:

```python
"""
Automated daily email with:
- P&L summary
- Trades executed
- Risk metrics
- Warnings/alerts
- Comparison to backtest
"""
```

### 9.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Dashboard | `src/monitoring/dashboard.py` | Real-time dashboard |
| Alerts | `src/monitoring/alerts.py` | Alert system |
| Daily report | `src/monitoring/daily_report.py` | Automated reports |

---

## PHASE 10: POST-DEPLOYMENT REVIEW

**Duration:** Ongoing  
**Objective:** Continuous improvement and monitoring.

### 10.1 Weekly Review Process

Every week:
1. Compare live performance to backtest
2. Analyze divergences
3. Review alerts/issues
4. Check regime conditions
5. Decision: continue / reduce / pause

### 10.2 Monthly Deep Dive

Every month:
1. Full performance attribution
2. Feature importance changes
3. Model drift analysis
4. Capacity utilization
5. Competition analysis
6. Decision: continue / retrain / modify / retire

### 10.3 Decay Detection

Monitor for edge decay:
- Rolling Sharpe declining
- Fill rates declining  
- Spreads tightening
- More adverse selection

If detected:
- Reduce size
- Investigate
- Modify or retire

### 10.4 Deliverables

| Deliverable | Path | Description |
|-------------|------|-------------|
| Review templates | `docs/review_templates/` | Weekly/monthly templates |
| Review logs | `reports/reviews/` | Historical reviews |

---

## FINAL DEPLOYMENT CHECKLIST

Before deploying real capital, every item must be checked:

### Data & Research
- [ ] Historical data validated, no gaps
- [ ] EDA completed, market structure understood
- [ ] Features validated, no lookahead bias
- [ ] Multiple strategy hypotheses tested

### Backtest
- [ ] Walk-forward validation (not simple split)
- [ ] Realistic transaction costs (calibrated)
- [ ] Market impact modeled
- [ ] Out-of-sample Sharpe > 1.5
- [ ] Statistical significance (p < 0.05 adjusted)

### Risk
- [ ] VaR/CVaR computed
- [ ] Max drawdown acceptable
- [ ] Tail risk analyzed
- [ ] Factor exposure understood
- [ ] Stress tested (historical + synthetic)

### Robustness
- [ ] Profitable across regimes
- [ ] Parameter sensitivity tested
- [ ] Not dependent on single period
- [ ] Capacity constraints understood

### Operations
- [ ] Execution model realistic
- [ ] Kill switches implemented and tested
- [ ] Monitoring dashboard live
- [ ] Alerting configured
- [ ] Disaster recovery documented

### Code Quality
- [ ] 80%+ test coverage
- [ ] CI/CD pipeline running
- [ ] Code reviewed
- [ ] Reproducible results

### Documentation
- [ ] Investment memo written
- [ ] Model card completed
- [ ] Risk disclosure documented
- [ ] Audit logging active

### Paper Trading
- [ ] 2+ weeks completed
- [ ] Results within 1σ of backtest
- [ ] No execution issues

### Sign-Off
- [ ] Operator understands all risks
- [ ] Rollback plan in place
- [ ] Human approval obtained

---

## PROJECT STRUCTURE

```
polymarket-alpha/
├── .github/
│   └── workflows/
│       └── ci.yml
├── config/
│   └── settings.yaml
├── data/
│   ├── raw/
│   │   ├── polymarket/
│   │   └── binance/
│   ├── processed/
│   │   ├── polymarket/
│   │   ├── binance/
│   │   └── aligned/
│   ├── features/
│   └── paper_trading/
├── docs/
│   ├── api_patterns.md
│   ├── data_schema.md
│   ├── feature_spec.yaml
│   ├── operational_risk.md
│   ├── disaster_recovery.md
│   ├── rollback_plan.md
│   ├── investment_memo.md
│   ├── model_card.md
│   └── review_templates/
├── notebooks/
│   ├── 00_knowledge_extraction.ipynb
│   ├── 02_01_paper_reproduction.ipynb
│   ├── 02_02_15min_analysis.ipynb
│   ├── 02_03_lead_lag_analysis.ipynb
│   ├── 02_04_volatility_regimes.ipynb
│   ├── 04_feature_selection.ipynb
│   ├── 05_strategy_comparison.ipynb
│   ├── 06_backtest_execution.ipynb
│   ├── 06b_execution_calibration.ipynb
│   ├── 06c_capacity_analysis.ipynb
│   ├── 06d_correlation_analysis.ipynb
│   ├── 06d_factor_analysis.ipynb
│   ├── 06e_stress_testing.ipynb
│   ├── 06f_regime_analysis.ipynb
│   ├── 07_statistical_validation.ipynb
│   └── 08_paper_trading_analysis.ipynb
├── papers/
│   └── unravelling_probabilistic_forest.pdf
├── reports/
│   ├── repo_analysis/
│   ├── figures/
│   ├── reviews/
│   ├── paper_analysis.md
│   ├── data_sources.md
│   ├── data_quality.md
│   ├── eda_findings.md
│   ├── hypotheses.md
│   ├── feature_validation.md
│   ├── feature_analysis.md
│   ├── strategy_development.md
│   ├── backtest_results.md
│   ├── execution_model.md
│   ├── capacity_analysis.md
│   ├── risk_analysis.md
│   ├── stress_test_results.md
│   ├── regime_analysis.md
│   ├── validation_report.md
│   └── paper_trading_report.md
├── resources/
│   ├── polymarket-agents/
│   ├── poly_data/
│   ├── polybot/
│   ├── btc-15min-bot/
│   ├── discountry-bot/
│   ├── kalshi-arb/
│   ├── poly-maker/
│   ├── mm-bot/
│   └── automated-mm/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── binance_collector.py
│   │   ├── polymarket_processor.py
│   │   ├── data_validator.py
│   │   ├── data_aligner.py
│   │   └── database.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── feature_builder.py
│   │   └── feature_validator.py
│   ├── strategies/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── random_baseline.py
│   │   ├── always_favorite.py
│   │   ├── momentum.py
│   │   ├── mean_reversion.py
│   │   ├── order_flow.py
│   │   ├── funding_rate.py
│   │   ├── ml_classifier.py
│   │   └── position_sizing.py
│   ├── backtest/
│   │   ├── __init__.py
│   │   ├── engine.py
│   │   ├── costs.py
│   │   ├── metrics.py
│   │   ├── validation.py
│   │   ├── market_impact.py
│   │   ├── fill_model.py
│   │   ├── latency.py
│   │   ├── capacity.py
│   │   ├── risk_metrics.py
│   │   ├── stress_test.py
│   │   ├── regime.py
│   │   └── multiple_testing.py
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── paper_trader.py
│   │   ├── live_trader.py
│   │   └── kill_switch.py
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── dashboard.py
│   │   ├── model_monitor.py
│   │   ├── audit_log.py
│   │   ├── alerts.py
│   │   └── daily_report.py
│   └── utils/
│       ├── __init__.py
│       ├── logging.py
│       └── visualization.py
├── tests/
│   ├── test_data/
│   ├── test_features/
│   ├── test_strategies/
│   ├── test_backtest/
│   ├── test_execution/
│   └── conftest.py
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## END OF SPECIFICATION

This document contains all specifications needed to build an institutional-grade ML trading system for Polymarket. Execute phases sequentially, complete all deliverables, and pass all gates before proceeding.

**Total estimated timeline:** 12-16 weeks to deployment-ready (with 2+ weeks paper trading)

**Success criteria:** A system that a hedge fund quant would approve for capital deployment, with full documentation, rigorous validation, and production-grade infrastructure.
