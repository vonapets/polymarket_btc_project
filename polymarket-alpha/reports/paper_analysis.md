# Paper Analysis: "Unravelling the Probabilistic Forest: Arbitrage in Prediction Markets"

**arXiv:** [2508.03474](https://arxiv.org/abs/2508.03474)  
**Authors:** Oriol Saguillo, Vahid Ghafouri, Lucianna Kiffer, Guillermo Suarez-Tangil  
**Data Period:** April 1, 2024 – April 1, 2025  
**Transactions Analyzed:** 86 million

---

## 1. Market Structure Findings

- **Scale:** Polymarket saw $3.7B+ total trading volume with tens of thousands of active users during the 2024 U.S. election cycle.
- **Market Types:** Markets consist of conditions (exhaustive, mutually exclusive outcomes). Each market has 1+ conditions, and the sum of all condition prices should equal $1.00.
- **Mispricings:** Pricing errors occur when `YES_price + NO_price ≠ $1.00` (within-condition), or when logically dependent cross-market positions violate probability axioms.
- **Volatility correlation:** Arbitrage opportunities arise most frequently during periods of high uncertainty/volatility. The paper filters to positions where no token is >$0.95 (>95% probability) to ensure sufficient liquidity.
- **Sector dominance:** Politics dominated arbitrage extraction (U.S. presidential election). Sports markets were notably underexploited — a potential untapped venue.

## 2. Arbitrage Taxonomy

### Market Rebalancing Arbitrage (Within Single Market/Condition)
- **Definition:** When the VWAP sum of all conditions within a single market deviates from $1.00 by more than $0.02.
- **Mechanism:** Buy all conditions when `sum < $1.00` (guaranteed $1.00 payout at resolution). Sell all when `sum > $1.00`.
- **Frequency:** Common during volatile periods, especially surrounding major events.

### Combinatorial Arbitrage (Across Markets)
- **Definition:** Exploiting pricing inconsistencies between logically dependent markets (e.g., "Team A wins semifinal" and "Team A wins final").
- **Mechanism:** Requires identifying market dependency graphs using textual embeddings (Linq-Embed-Mistral) and LLM-based relationship extraction.
- **Complexity:** `O(2^{n+m})` naive comparison. The paper uses heuristic reduction (temporal proximity, topical similarity) to make it tractable.
- **Detected pairs:** 13 dependent U.S. election pairs found; 5 had executed arbitrage. Example profits: $60K, $18K, $16K from individual pairs.

### Which Extracted More Profit?
- **Within single markets:** $29.01M (buying YES: $11.1M, buying NO: $17.3M, selling YES: $612K)
- **Across markets (combinatorial):** ~$95K across 5 detected pairs
- **Total realized estimate:** $39.6M

## 3. Algorithm Details

### Frank-Wolfe Optimization
- Used for projecting probability distributions onto the simplex when solving for optimal arbitrage positions across multiple conditions.
- Iterative algorithm that maintains feasibility at each step (conditional gradient).

### Bregman Projection
- Used for measuring distance between probability distributions (KL divergence on the simplex).
- Finding the closest point on the probability simplex to the observed market prices.
- Enables efficient computation of arbitrage bounds.

### Computational Complexity
- Naive: `O(2^{n+m})` comparisons for n conditions across m markets — intractable at scale.
- Heuristic reduction: temporal filtering + embedding similarity + LLM relationship extraction reduces to manageable pairwise comparisons.

## 4. Empirical Results

| Metric | Value |
|--------|-------|
| **Total transactions analyzed** | 86 million |
| **Time period** | April 2024 – April 2025 |
| **Total estimated profit extracted** | $39.6 million |
| **Top trader profit** | $2.01 million (4,049 trades → $496/trade average) |
| **Dominant strategy** | Buying "NO" ($17.3M, 44% of total) |
| **Second strategy** | Buying "YES" ($11.1M, 28% of total) |
| **Selling strategies** | Much less profitable ($612K YES, $4.3K NO) |

### Profit Distribution
- Extremely concentrated: top 10 traders captured the vast majority of profit.
- Top traders show "bot-like behavior" in transaction frequency.
- Heavy-tail distribution — a few sophisticated actors dominate.

### Key Observations
- Non-atomic execution risk: placing multiple orders across conditions is NOT atomic on Polymarket, meaning partial fills create residual risk.
- Minimum profit threshold used: $0.05 on the dollar.
- Price staleness: positions with no trades in 5,000+ blocks (2.5 hours) are zeroed out.

## 5. Implications for Our Strategy

### What Inefficiencies Remain for Directional Prediction?
1. **Complete-set arbitrage is already heavily competed.** The $40M extraction means sophisticated bots (gabagool, etc.) are actively policing within-market mispricings. Our directional strategy must not compete on complete-set arb — it must compete on *prediction accuracy*.
2. **Directional edge is orthogonal to arbitrage.** Arbitrageurs are direction-agnostic (they buy both sides). A model that predicts *which* direction BTC moves can extract edge even in the presence of arbitrageurs.
3. **Inefficiency in 15-minute markets remains unexploited.** The paper focuses on political/sports/event markets, not crypto 15-minute markets. The 15-minute crypto markets are structurally different (tied to Binance prices) and may have different mispricing patterns.

### How Competitive Is the Landscape?
- **Very competitive for arbitrage:** Top traders use sophisticated bots with high-frequency execution.
- **Less competitive for directional prediction:** The paper identifies no evidence of ML-based directional trading strategies. The competitive moat for directional prediction comes from feature engineering (exchange data), not execution speed.
- **Low capital requirements help:** The top arbitrageurs deploy large capital. Our sub-$1K approach competes on intelligence rather than capital deployment.

### Transaction Cost Implications
- Polymarket uses a CLOB with gasless trading (via Builder Program).
- No explicit trading fee for most orders, but:
  - Bid-ask spread is typically 2-5 cents on 15-minute markets
  - Maker rebates may partially offset costs
  - Complete-set arbitrageurs tighten spreads, which benefits directional traders
- The paper's minimum $0.05 profit threshold suggests that consistent 5%+ edge per trade is achievable for well-positioned traders.
