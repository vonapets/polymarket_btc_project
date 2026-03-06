# Repository Analysis: automated-mm

## Overview
- **Purpose:** Fork of poly-maker with enhanced automated market selection and reward-optimized pricing
- **Language:** Python 3.9+
- **Author:** @terrytrl100 (fork of @defiance_cr)
- **License:** MIT

## Architecture
- Same module structure as poly-maker: `poly_data`, `poly_merger`, `poly_stats`, `poly_utils`, `data_updater`
- Enhanced with `update_selected_markets.py` for automated market selection

## Key Enhancements Over poly-maker
1. **Reward-optimized pricing:** Formula `S = ((v - s) / v)^2` where v=max_spread, s=distance from mid. Places orders at ~15% of max_spread for optimal reward/fill balance.
2. **Automated market selection:** Two modes:
   - Profitability mode: `score = gm_reward_per_100 / (volatility_sum + 1)`, filters by reward≥1%, vol<20, spread<0.1, price 0.1-0.9
   - High reward mode: Minimum daily reward threshold (e.g., ≥$100/day)
3. **Reduced order churn:** 30s cooldown, 1.5% price diff threshold, 25% size diff threshold → 95% reduction in cancellations
4. **Two-sided market making:** Simultaneous buy/sell even without positions
5. **Maker reward tracking:** Snapshots every 5 minutes to Google Sheets

## Lessons Learned
- Polymarket has maker reward incentives — reward formula is documented
- Order churn (gas fees from constant cancel/replace) is a significant cost
- Volatility-based market filtering (vol_sum < 20) helps select stable markets
- Profitability scoring provides a data-driven market selection framework

## Reusable Components
- **Adapt:** Reward formula, profitability scoring methodology, order churn reduction thresholds
- **Follow:** Automated market selection patterns, Google Sheets for config/monitoring
- **Avoid:** MM strategy itself (marginal profitability even with optimizations)
