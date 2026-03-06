# Twitter/X Intelligence Sources

## Tier 1: Official / High-Signal Accounts

| # | Handle | Relevance | Key Alpha | Links |
|---|--------|-----------|-----------|-------|
| 1 | **@Polymarket** | Platform updates | Market type announcements, API changes, Builder Program updates, fee structure changes, new crypto 15-min markets | https://twitter.com/Polymarket |
| 2 | **@defiance_cr** (warproxxx) | Market maker / poly-maker author | Publicly stated poly-maker is unprofitable. Published open-source MM code. Experience summary: https://x.com/defiance_cr/status/1906774862254800934 | https://twitter.com/defiance_cr |
| 3 | **@gabagool22** | Top Polymarket trader | Known for complete-set arbitrage strategy on 15-min crypto markets. High win rate. Bot-like execution. Strategy reverse-engineered in polybot. | N/A (mostly known from on-chain) |
| 4 | **@ent0n29** | polybot author | Builds execution infrastructure. Reverse-engineers successful trader strategies. Building AWARE fund on top of polybot. | https://twitter.com/ent0n29 |
| 5 | **@0xPolygonDeFi** | Polygon infrastructure | Settlement layer updates, gas optimization, Polygon PoS changes affecting execution | https://twitter.com/0xPolygonDeFi |

## Tier 2: Strategy Practitioners & Builders

| # | Handle | Relevance | Key Alpha |
|---|--------|-----------|-----------|
| 6 | **@krajekis** (FrondEnt) | BTC 15m assistant author | Built Chainlink oracle price feed integration. Revealed Polymarket uses Chainlink for crypto settlement. |
| 7 | **@PendulumFlow** | poly_data contributor | Fixed missing data points in Goldsky orderFilled dataset. Community data quality advocate. |
| 8 | **Polymarket Discord** (general) | Community discussions | API bugs, new market announcements, liquidity observations, order book depth reports |
| 9 | **r/Polymarket** (Reddit) | Strategy discussions | gabagool strategy explanation threads, copy trading analysis, fee structure deep-dives |
| 10 | **CoinsBench** (blog) | Technical analysis | Detailed gabagool strategy reverse-engineering article, bot architecture writeups |

## Tier 3: Market Structure Intelligence

| # | Handle/Source | Relevance | Key Alpha |
|---|---------------|-----------|-----------|
| 11 | **Polymarket Docs** | Fee structure | Taker fees on crypto markets fund maker rebates. Most markets fee-free. |
| 12 | **Polymarket Builder Program** | Execution infrastructure | $2.5M+ in developer grants. Gasless transactions. Volume-based USDC rewards. Verified+ status. |
| 13 | **Phemex Blog** | Strategy analysis | gabagool achieving high win rates in 15-min markets. Emotional trading creates mispricings. |
| 14 | **Medium "@quantvps"** | Bot architecture | ML models for pricing discrepancies, real-time order flow analysis patterns |

## Key Intelligence Gathered

### Fee Structure (Critical for Edge Calculation)
- **Most markets:** No trading fees
- **Crypto markets (including 15-min):** Taker fees enabled → fund maker rebates
- **Taker fee formula:** Varies by probability, highest at 50%, decreases toward extremes
- **Builder Program:** Gasless transactions, API keys, volume tracking
- **Implication:** As makers (limit orders), we can EARN rebates. As takers (market orders), we pay fees.

### Competitive Landscape
1. **gabagool22** — Complete-set arb, direction-agnostic, sub-second execution
2. **Copy trading bots** — Follow successful wallets with delay (unprofitable due to lag)
3. **Spike detection bots** — Mean reversion on extreme moves (similar to flash crash strategy)
4. **Insider bet detection** — AI-powered suspicious pattern detection → human traders
5. **Market making bots** — Two-sided liquidity provision (largely unprofitable now)

### Our Competitive Advantage
- **No ML directional predictor exists publicly** — all competitors are arb, MM, or LLM-based sentiment
- **Exchange order flow features** are not used by any known public system
- **We are uniquely positioned** to be the first systematic ML directional trader on Polymarket 15-min markets
