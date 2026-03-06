# Competitor / Similar Project Analysis

## Direct Competitors (ML on Polymarket)

### 1. NavnoorBawa/polymarket-prediction-system — Risk Level: LOW
- **Approach:** XGBoost + LightGBM + stacking ensembles for Polymarket outcome prediction
- **Features:** RSI, volatility, live trading data from Polymarket API
- **Output:** Buy/sell/hold signals with confidence scores
- **Strengths:** Multi-model ensemble approach, trading signal generation
- **Weaknesses:** Uses only Polymarket-derived features (no exchange data). No published backtesting results. No evidence of profitability. Standard ML pipeline without microstructure features.
- **Overlap with us:** LOW — they predict general market outcomes; we predict short-term BTC direction using exchange data
- **Blind spot revealed:** They don't use Binance order flow, funding rates, or OI — these are our primary features

### 2. dev-protocol/polymarket-ai-trading-bot — Risk Level: MEDIUM
- **Approach:** ML pipeline predicting UP token price move (+$0.01-0.02) within 5 seconds
- **Features:** Real-time order book + spot data
- **Target:** Very short horizon (5s) on 15-min crypto markets
- **Strengths:** Uses orderbook data (similar to our approach), short-horizon focus
- **Weaknesses:** 5-second horizon may be too short (noise dominates), TypeScript implementation
- **Overlap with us:** MEDIUM — same market (crypto 15-min), same feature type (orderbook), but radically different horizon
- **Blind spot revealed:** Our 15-minute horizon allows for more robust feature engineering and avoids tick-level noise

### 3. FrondEnt/PolymarketBTC15mAssistant — Risk Level: LOW  
- **Approach:** Rule-based TA scoring (RSI, MACD, VWAP, Heiken Ashi, Delta 1/3m)
- **Features:** Chainlink price feed, Binance spot, Polymarket orderbook
- **Output:** LONG/SHORT percentage
- **Strengths:** Reveals Chainlink oracle usage. Good real-time data integration.
- **Weaknesses:** Rule-based (not ML), simple TA indicators unlikely to provide edge
- **Overlap with us:** LOW — rule-based vs our ML approach
- **Blind spot revealed:** They identified Chainlink as the settlement oracle — we must track this

### 4. Polyseer (open-source, Reddit) — Risk Level: NONE
- **Approach:** Multi-agent LLM system for prediction market research
- **Purpose:** Generates comprehensive reports with thesis + opposing case + probability estimate
- **Overlap with us:** NONE — event-based markets, not crypto 15-min
- **Insight:** LLM-based reasoning works for event markets but not for sub-daily crypto moves

## Indirect Competitors (Strategy-Level)

### 5. gabagool22 (via polybot) — Risk Level: HIGH (but orthogonal)
- **Strategy:** Complete-set arbitrage (buy UP + DOWN when combined < $1.00)
- **Execution:** Sub-second latency, inventory management, maker mode
- **Key insight:** Direction-agnostic. Does NOT compete with directional predictors.
- **Impact on us:** Actually BENEFICIAL — gabagool tightens spreads, which reduces our execution costs

### 6. Flash Crash Bots (discountry-bot, spike detection) — Risk Level: LOW
- **Strategy:** Buy when probability drops 30%+ in 10 seconds (mean reversion)
- **Weakness:** Reactive, not predictive. Only works on extreme moves.
- **Impact on us:** Minimal overlap — they act on large moves, we predict direction systematically

### 7. Copy Trading Bots — Risk Level: MEDIUM (defensive concern)
- **Strategy:** Monitor successful wallets, replicate their trades with delay
- **Impact on us:** If we become profitable, copy traders will follow our wallet
- **Mitigation:** Use position obfuscation, randomize trade timing, split orders across sub-wallets

## Competitive Landscape Summary

```
                    Prediction Accuracy
                         HIGH
                          |
    OUR STRATEGY ★        |        ML Competitors
    (Exchange features +  |        (Polymarket-only features)
     15-min horizon)      |
                          |
    ──────────────────────┼──────────────────────
                          |
    Flash Crash Bots      |        gabagool / Arb Bots
    (Reactive)            |        (Direction-agnostic)
                          |
                         LOW
              SHORT ──────┼────── LONG
                     Horizon
```

## Key Insight: Our Competitive Moat

1. **Feature engineering from exchange data** → No public competitor uses Binance order flow, funding rate, OI
2. **15-min prediction horizon** → Sweet spot between noise (5s) and competition (1h+)
3. **Conditional density estimation** → Probabilistic approach, not point prediction
4. **Cost-aware optimization** → Taker fee + spread modeling in backtesting
5. **No overlap with arbitrageurs** → We are directional; they are direction-agnostic
