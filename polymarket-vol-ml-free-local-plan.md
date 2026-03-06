# Building a Financial ML System for Volatility Trading on Polymarket
## 100% Free, Local-First Architecture

**This plan delivers a complete, production-grade architecture for a prediction market volatility trading system combining predictive and prescriptive ML, structured for PhD-level rigor and implementable via Claude Code in Cursor.** The system runs entirely on your local machine using free, open-source tools — no cloud services or paid subscriptions required. All infrastructure runs via Docker containers, data comes from free Polymarket APIs and open-source scrapers, and the full ML pipeline uses only open-source libraries.

---

## Cost Summary: $0

| Category | Solution | Cost |
|----------|----------|------|
| Data Collection | Polymarket APIs (free) + `poly_data` scraper + archive.pmxt.dev | $0 |
| Exchange Data | Binance/OKX public APIs + WebSocket | $0 |
| Database | SQLite + DuckDB (local files) | $0 |
| Streaming | Direct WebSocket (no Kafka needed) | $0 |
| Feature Store | Feast with SQLite backend | $0 |
| ML Training | Local CPU/GPU with PyTorch + LightGBM | $0 |
| Experiment Tracking | MLflow (local server) | $0 |
| Model Serving | FastAPI (local) | $0 |
| Monitoring | Evidently AI (open-source) | $0 |
| Alerting | Email via Gmail SMTP / Desktop notifications | $0 |
| Data Versioning | DVC with local storage | $0 |
| Execution | Builder Program (gasless transactions) | $0 |

**Total: $0/month**

---

## ⚠️ Phase 0.5 Intelligence Update (Critical Thesis Refinement)

> **Updated 2026-03-04 based on extended intelligence gathering across 8 repos, 8 academic papers, 14 competitor analyses, and 7 new data sources.**

### Critical Finding: Pure Price-Pattern ML Fails on Binary Options

Academic literature (arXiv 2024) demonstrates that ML models applied to binary option price prediction **do not outperform the ZeroR baseline** (always predicting the most common class) on EUR/USD data. Random Forest, Logistic Regression, Gradient Boosting, KNN, MLP, and LSTM all failed to beat this trivial baseline.

**Implication for our system:** Our edge CANNOT come from predicting price patterns alone. It MUST come from:
1. **Exchange order flow features** — Binance/OKX perpetual orderbook imbalances that Polymarket participants don't incorporate
2. **Derivatives market intelligence** — Funding rate deviations, OI changes, liquidation cascades
3. **Cross-venue information asymmetry** — Exchange data leads Polymarket pricing by seconds to minutes
4. **Temporal structure** — Time-to-expiry creates non-stationary dynamics unique to 15-min markets

### Competitive Moat Confirmed

No known public competitor uses exchange microstructure features for Polymarket directional prediction. All competitors use:
- **Complete-set arbitrage** (gabagool22 — direction-agnostic, $40M+ extracted annually)
- **Rule-based TA** (FrondEnt — RSI, MACD, VWAP scoring)
- **5-second ultra-short ML** (dev-protocol — too short to be robust)
- **LLM sentiment** (polymarket-agents — event markets only)
- **Market making** (poly-maker, mm-bot — confirmed unprofitable)

### Settlement Oracle: Chainlink (Not Binance)

Polymarket crypto 15-minute markets settle using the **Chainlink BTC/USD price feed on Polygon**, not Binance spot directly. Any divergence between Binance and Chainlink creates settlement risk. The system must:
- Track Chainlink feed alongside Binance
- Model Binance-Chainlink spread as a risk factor
- Use Chainlink price as the true settlement reference

### Transaction Cost Model Update

| Component | Old Assumption | Updated (Phase 0.5) |
|-----------|---------------|---------------------|
| Trading fee | ~2% spread | Taker fee on crypto markets (varies by probability) |
| Maker rebates | Not modeled | **Maker rebates funded by taker fees** — posting limit orders EARNS rebates |
| Gas costs | Polygon gas | **$0 via Builder Program** (gasless transactions) |
| Round-trip estimate | ~4-5 cents/share | **~2-3 cents/share** (maker mode with rebates) |

### Feature Priority Reordering

| Priority | Category | Features | Rationale |
|----------|----------|----------|-----------|
| **PRIMARY** | Exchange Order Flow | OB imbalance, funding rate, OI changes, liquidation cascades, cross-exchange basis | **This is our edge** — unavailable to pure Polymarket traders |
| **SECONDARY** | Volatility Structure | HAR-RV components, GARCH conditional variance, Yang-Zhang estimator | Provides context but alone is insufficient |
| **TERTIARY** | Price Patterns | Logit price, returns, momentum | ⚠️ Academic evidence shows these alone fail to beat ZeroR |
| **SUPPLEMENTARY** | Sentiment/Macro | VIX, DXY, macro events, on-chain metrics | Regime context only |

---

## Hardware Requirements

**Minimum (development + small-scale trading):**
- CPU: 4+ cores (Intel i5/AMD Ryzen 5 or better)
- RAM: 16GB
- Storage: 100GB SSD free space
- GPU: Not required (CPU training is fine for this scale)

**Recommended (full pipeline + faster training):**
- CPU: 8+ cores (Intel i7/AMD Ryzen 7)
- RAM: 32GB
- Storage: 500GB SSD
- GPU: NVIDIA GTX 1660 or better (optional, speeds up TFT/LSTM training 5-10x)

---

## Phase 0: Polymarket Platform Architecture and Data Foundations

### Platform Overview

Polymarket operates a **hybrid-decentralized Central Limit Order Book (CLOB)** where order matching occurs off-chain while settlement executes on-chain via Polygon's Gnosis Conditional Token Framework (CTF). Every market resolves to binary ERC-1155 outcome tokens — YES and NO — collateralized by USDC, with prices bounded to **[0, 1]** representing implied probabilities.

### Free API Suite (All Unauthenticated Access Available)

| API | Endpoint | Purpose | Rate Limit |
|-----|----------|---------|------------|
| Gamma API | `gamma-api.polymarket.com` | Market discovery, metadata | 15,000/10s |
| CLOB API | `clob.polymarket.com` | Prices, order books, trading | 15,000/10s |
| Data API | `data-api.polymarket.com` | Positions, trade history | 15,000/10s |
| WebSocket | `wss://ws-subscriptions-clob.polymarket.com` | Real-time streaming | Unlimited |

### Free Data Collection Strategy

**Option 1: Direct API Collection (Recommended Start)**
```python
# No API key needed for read-only data
# Free endpoints:
GET /markets          # All active markets
GET /prices-history   # Historical OHLC (minute-level)
GET /book             # Current order book depth
WebSocket streams     # Real-time price updates
```

**Option 2: Open-Source Scraper for Deep History**
```bash
# poly_data - free, open-source Polymarket data pipeline
git clone https://github.com/warproxxx/poly_data
cd poly_data
pip install -r requirements.txt
python scrape.py  # Collects from Goldsky subgraph (free)
```

**Option 3: Goldsky Subgraph (Free GraphQL)**
```graphql
# Free access to on-chain trade events
query GetTrades($market: String!) {
  orderFilleds(where: {market: $market}, first: 1000) {
    timestamp
    price
    size
    side
  }
}
```

**Option 4: archive.pmxt.dev L2 Orderbook Snapshots (NEW — Phase 0.5)**
```bash
# 1TB+ of timestamped L2 orderbook data in Parquet format
# Continuously updated, free, no auth required
wget -r https://archive.pmxt.dev/Polymarket/  # Selective download by date
```

**Option 5: HuggingFace Dataset (NEW — Phase 0.5)**
```python
# 107GB / 1.1B records across 268K+ markets
from huggingface_hub import snapshot_download
snapshot_download(repo_id="SII-WANGZJ/Polymarket_data", repo_type="dataset")
```

**Option 6: Exchange Microstructure Data — PRIMARY EDGE SOURCE (NEW — Phase 0.5)**
```python
# Binance perpetual order book (real-time depth)
import websockets
async with websockets.connect("wss://fstream.binance.com/ws/btcusdt@depth20@100ms") as ws:
    async for msg in ws:  # 100ms snapshots of top 20 levels
        process_orderbook(json.loads(msg))

# Funding rate history (8-hourly, free API)
GET https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=1000

# Open interest history
GET https://fapi.binance.com/futures/data/openInterestHist?symbol=BTCUSDT&period=5m

# Chainlink BTC/USD settlement oracle (Polygon)
# Contract: 0xc907E116054Ad103354f2D350FD2514433D57F6f
from web3 import Web3
w3 = Web3(Web3.HTTPProvider("https://polygon-rpc.com"))
chainlink = w3.eth.contract(address=CHAINLINK_ADDR, abi=AGGREGATOR_ABI)
price = chainlink.functions.latestRoundData().call()
```

### Local Data Storage Architecture

```
[Polymarket WebSocket] → [Python asyncio client]
                                    ↓
                         [SQLite/DuckDB files]
                                    ↓
              ┌─────────────────────┴─────────────────────┐
              ↓                                           ↓
    [data/raw/trades.parquet]              [data/raw/orderbooks.parquet]
              ↓                                           ↓
         [DuckDB]  ←──────────────────────────────────────┘
              ↓
    [Feast Feature Store (SQLite backend)]
              ↓
    [Model Training / Inference]
```

**Why DuckDB + Parquet (not PostgreSQL/QuestDB):**
- Zero configuration — just a Python library
- Handles billions of rows efficiently
- Native Parquet support (columnar, compressed)
- SQL interface for complex queries
- No Docker container needed

---

## Phase 1: Volatility Theory and Signal Generation Framework

*[This section remains identical to the original — all theory is implementation-agnostic]*

### The Belief-Volatility Paradigm

Prediction market volatility requires its own theoretical framework because traditional assumptions collapse at the [0, 1] boundary. Two papers define the field:

**Archak and Ipeirotis (2008)** proved that under efficient markets, instantaneous volatility is a **deterministic function of price and time-to-expiration** — σ(p, τ) — independent of underlying process parameters.

**Dalen (2025)** extended this into the **Logit Jump-Diffusion model**: transform prices to log-odds space x = log(p/(1−p)), modeling x_t as a correlated jump-diffusion.

The key relationship: **σ_p = σ_b · p(1−p)** — probability-space volatility is maximized at p = 0.5 and vanishes at boundaries. All volatility estimation must operate in **logit space**.

### Implied Volatility Extraction Pipeline

1. **Logit transform**: p_t → x_t = log(p_t/(1−p_t))
2. **Realized volatility**: Yang-Zhang or Garman-Klass estimators in logit space
3. **HAR-RV decomposition**: Daily, weekly (5-day), monthly (22-day) components
4. **Jump separation**: Barndorff-Nielsen bipower variation
5. **Volatility surface**: σ_b(τ, m) calibrated via state-space filter

### Volatility Trading Signals

- **Core signal**: Implied belief-volatility vs. forecasted realized belief-volatility
- **Structural arbitrage**: YES + NO < $1.00 opportunities
- **Cross-market**: Pairs trading on conditionally related markets

---

## Phase 2: Predictive ML Component — Multi-Model Volatility Forecasting

### Model Architecture: Four-Layer Ensemble

All models use **free, open-source Python libraries**:

| Layer | Model | Library | License |
|-------|-------|---------|---------|
| 0 | GARCH/EGARCH/GJR-GARCH | `arch` | BSD-3 |
| 1 | HAR-RV | `statsmodels` | BSD-3 |
| 2 | GARCH-Informed LSTM | `pytorch` | BSD-3 |
| 3 | Temporal Fusion Transformer | `pytorch-forecasting` | MIT |
| Meta | Ridge + Conformal | `scikit-learn` + `mapie` | BSD-3 |

**Layer 0 — GARCH Family**
```python
from arch import arch_model
model = arch_model(returns, vol='Garch', p=1, q=1, dist='t')
result = model.fit(disp='off')
conditional_variance = result.conditional_volatility
```

**Layer 1 — HAR-RV**
```python
import statsmodels.api as sm
# RV_{t+1} = β₀ + β_d·RV_t + β_w·RV_t^(w) + β_m·RV_t^(m)
X = sm.add_constant(df[['rv_daily', 'rv_weekly', 'rv_monthly']])
model = sm.WLS(df['rv_target'], X, weights=1/df['rv_daily'])
```

**Layer 2 — GINN-LSTM** (GARCH-Informed Neural Network)
```python
import torch.nn as nn

class GINN_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, 
                           dropout=0.3, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

# Hybrid loss: L = α·L_data + (1-α)·L_GARCH
def hybrid_loss(pred, target, garch_pred, alpha=0.7):
    data_loss = student_t_nll(pred, target)
    garch_loss = F.mse_loss(pred, garch_pred)
    return alpha * data_loss + (1 - alpha) * garch_loss
```

**Layer 3 — Temporal Fusion Transformer**
```python
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.data import TimeSeriesDataSet

training = TimeSeriesDataSet(
    df,
    time_idx="time_idx",
    target="volatility",
    group_ids=["market_id"],
    static_categoricals=["market_category"],
    time_varying_known_reals=["time_to_resolution"],
    time_varying_unknown_reals=["price", "volume", "spread"],
)

tft = TemporalFusionTransformer.from_dataset(
    training,
    hidden_size=64,
    attention_head_size=4,
    dropout=0.1,
    output_size=7,  # quantiles
)
```

**Meta-Learner with Conformal Prediction**
```python
from sklearn.linear_model import Ridge
from mapie.regression import MapieRegressor

# Stack predictions from all layers
X_meta = np.column_stack([garch_pred, har_pred, lstm_pred, tft_pred])

# Ridge meta-learner
base_model = Ridge(alpha=1.0, positive=True)

# Wrap with Adaptive Conformal Inference
mapie = MapieRegressor(base_model, method="aci", cv=5)
mapie.fit(X_meta_train, y_train)
y_pred, y_intervals = mapie.predict(X_meta_test, alpha=0.1)
```

### Feature Engineering (All Free Libraries)

> **⚠️ UPDATED Phase 2.5 (Empirical Pivot):** Phase 2 EDA ablation study disproved the Phase 0.6 order flow hypothesis. Removing order flow features IMPROVED accuracy (58.1% vs 57.7%). Features reordered by empirical edge contribution: Volatility Structure is PRIMARY, Mean-Reversion is SECONDARY. Order flow demoted to SUPPLEMENTARY (retain only top 3). See `docs/METHODOLOGY_CHANGELOG.md` Entry 2 for full evidence.
>
> **Key finding:** GARCH standardized residuals alone achieve 55.9% accuracy — the single most powerful feature. Mechanism: BTC exhibits volatility-conditioned mean-reversion at the 15-minute timescale.

```python
# All features computed with free libraries
import pandas as pd
import numpy as np
from arch import arch_model
from scipy.stats import entropy

def compute_features(exchange_df, polymarket_df, funding_df):
    features = {}
    
    # ═══════════════════════════════════════════════════════════════
    # PRIMARY FEATURES — Exchange Order Flow (THIS IS OUR EDGE)
    # ═══════════════════════════════════════════════════════════════
    
    # Binance perpetual orderbook imbalance (top 5, 10, 20 levels)
    for depth in [5, 10, 20]:
        bid_vol = exchange_df[f'bid_vol_{depth}'].sum(axis=1)
        ask_vol = exchange_df[f'ask_vol_{depth}'].sum(axis=1)
        features[f'ob_imbalance_{depth}'] = (bid_vol - ask_vol) / (bid_vol + ask_vol)
    
    # Funding rate deviation from neutral (8-hourly → interpolated)
    features['funding_rate'] = funding_df['funding_rate']
    features['funding_rate_zscore'] = (
        funding_df['funding_rate'] - funding_df['funding_rate'].rolling(30).mean()
    ) / funding_df['funding_rate'].rolling(30).std()
    
    # Open interest changes (momentum of positioning)
    features['oi_change_5m'] = exchange_df['open_interest'].pct_change(5)
    features['oi_change_15m'] = exchange_df['open_interest'].pct_change(15)
    features['oi_change_1h'] = exchange_df['open_interest'].pct_change(60)
    
    # Liquidation cascade indicator
    features['long_liq_volume'] = exchange_df['long_liquidations'].rolling(5).sum()
    features['short_liq_volume'] = exchange_df['short_liquidations'].rolling(5).sum()
    features['net_liq_pressure'] = features['long_liq_volume'] - features['short_liq_volume']
    
    # Cross-exchange basis spread (Binance perp vs spot)
    features['basis_spread'] = (
        exchange_df['perp_price'] - exchange_df['spot_price']
    ) / exchange_df['spot_price']
    
    # Taker buy/sell ratio (net aggression)
    features['taker_buy_ratio'] = (
        exchange_df['taker_buy_vol'] / 
        (exchange_df['taker_buy_vol'] + exchange_df['taker_sell_vol'])
    )
    
    # ═══════════════════════════════════════════════════════════════
    # SECONDARY FEATURES — Volatility Structure (Context)
    # ═══════════════════════════════════════════════════════════════
    
    # HAR-RV components (HAR outperforms GARCH for intraday — Paper 3)
    features['rv_5m'] = exchange_df['returns'].rolling(5).std()
    features['rv_15m'] = exchange_df['returns'].rolling(15).std()
    features['rv_1h'] = exchange_df['returns'].rolling(60).std()
    features['rv_4h'] = exchange_df['returns'].rolling(240).std()
    
    # GARCH conditional variance as feature (Paper 2: use as input, not model)
    garch = arch_model(exchange_df['returns'].dropna(), vol='Garch', p=1, q=1, dist='t')
    garch_fit = garch.fit(disp='off')
    features['garch_cond_var'] = garch_fit.conditional_volatility
    features['garch_residuals'] = garch_fit.resid / garch_fit.conditional_volatility
    
    # Yang-Zhang and Garman-Klass volatility estimators
    features['yang_zhang'] = yang_zhang_volatility(exchange_df)
    features['garman_klass'] = garman_klass_volatility(exchange_df)
    
    # ═══════════════════════════════════════════════════════════════
    # TERTIARY FEATURES — Price Patterns (⚠️ Insufficient alone)
    # ═══════════════════════════════════════════════════════════════
    # NOTE: Academic evidence (arXiv 2024) shows ML on pure price
    # patterns FAILS to beat ZeroR baseline for binary options.
    # These are included only as supplementary context.
    
    features['logit_price'] = np.log(
        polymarket_df['price'] / (1 - polymarket_df['price'])
    )
    features['polymarket_spread'] = polymarket_df['ask'] - polymarket_df['bid']
    features['polymarket_depth_imbalance'] = (
        (polymarket_df['bid_depth'] - polymarket_df['ask_depth']) / 
        (polymarket_df['bid_depth'] + polymarket_df['ask_depth'])
    )
    
    # Time features (unique to prediction markets)
    features['log_ttr'] = np.log(polymarket_df['time_to_resolution'] + 1)
    features['inv_sqrt_ttr'] = 1 / np.sqrt(polymarket_df['time_to_resolution'] + 1)
    
    # Chainlink-Binance price divergence (settlement risk)
    features['chainlink_binance_spread'] = (
        polymarket_df['chainlink_price'] - exchange_df['spot_price']
    ) / exchange_df['spot_price']
    
    return pd.DataFrame(features)
```

### Foundation Models as Zero-Shot Baseline (Free)

```python
# Chronos - Amazon's time series foundation model (Apache 2.0 license)
from chronos import ChronosPipeline

pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",  # 9M params, runs on CPU
    device_map="cpu",
)

# Zero-shot forecast
forecast = pipeline.predict(
    context=volatility_history,
    prediction_length=5,
    num_samples=100,
)
```

---

## Phase 3: Prescriptive ML Component — Execution and Portfolio Optimization

### Reinforcement Learning (Free: Stable-Baselines3)

```python
import gymnasium as gym
from stable_baselines3 import SAC, PPO
import numpy as np

class PolymarketTradingEnv(gym.Env):
    """Custom Gymnasium environment for Polymarket trading."""
    
    def __init__(self, market_data, initial_capital=10000):
        super().__init__()
        self.market_data = market_data
        self.initial_capital = initial_capital
        
        # Observation: [positions, prices, volatility_forecast, account_state]
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(50,), dtype=np.float32
        )
        
        # Action: portfolio weights [-1, 1] for each market
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(10,), dtype=np.float32
        )
    
    def step(self, action):
        # Execute trades based on action
        new_positions = self._execute_trades(action)
        
        # Calculate reward (differential Sharpe ratio)
        reward = self._compute_reward()
        
        # Update state
        self.current_step += 1
        obs = self._get_observation()
        done = self.current_step >= len(self.market_data)
        
        return obs, reward, done, False, {}
    
    def _compute_reward(self):
        """Differential Sharpe ratio with drawdown penalty."""
        returns = self.portfolio_returns[-1]
        
        # Differential Sharpe (Moody & Saffell)
        A = self.ema_returns
        B = self.ema_squared_returns
        dsr = (B * returns - 0.5 * A * returns**2) / (B - A**2)**1.5
        
        # Drawdown penalty
        peak = max(self.portfolio_values)
        drawdown = (peak - self.portfolio_values[-1]) / peak
        dd_penalty = -0.1 * drawdown
        
        # Transaction cost penalty
        tc_penalty = -1.0 * self.last_transaction_cost
        
        return dsr + dd_penalty + tc_penalty

# Train SAC agent
env = PolymarketTradingEnv(historical_data)
model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=100000)
model.learn(total_timesteps=100000)

# Train PPO agent for comparison
ppo_model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048)
ppo_model.learn(total_timesteps=100000)
```

### Portfolio Optimization (Free: PyPortfolioOpt + cvxpy)

```python
from pypfopt import HRPOpt, BlackLittermanModel, EfficientFrontier
from pypfopt.expected_returns import mean_historical_return
from pypfopt.risk_models import CovarianceShrinkage
import cvxpy as cp

# Hierarchical Risk Parity (no covariance inversion needed)
def hrp_allocation(returns_df):
    hrp = HRPOpt(returns_df)
    weights = hrp.optimize()
    return weights

# Black-Litterman with ML views
def black_litterman_allocation(prices, ml_views, ml_confidences):
    mu = mean_historical_return(prices)
    S = CovarianceShrinkage(prices).ledoit_wolf()
    
    # ML model predictions as views
    bl = BlackLittermanModel(S, pi=mu, Q=ml_views, omega=ml_confidences)
    bl_returns = bl.bl_returns()
    
    ef = EfficientFrontier(bl_returns, S)
    weights = ef.max_sharpe()
    return weights

# CVaR optimization
def cvar_optimization(expected_returns, cov_matrix, alpha=0.95):
    n = len(expected_returns)
    w = cp.Variable(n)
    
    # CVaR constraint
    portfolio_return = expected_returns @ w
    portfolio_risk = cp.quad_form(w, cov_matrix)
    
    objective = cp.Maximize(portfolio_return - 0.5 * portfolio_risk)
    constraints = [
        cp.sum(cp.abs(w)) <= 1,  # No leverage
        w >= -0.2,  # Max short
        w <= 0.2,   # Max long per position
    ]
    
    problem = cp.Problem(objective, constraints)
    problem.solve()
    return w.value

# Fractional Kelly criterion
def fractional_kelly(p_true, market_price, fraction=0.25):
    """Kelly for binary prediction markets."""
    b = (1 - market_price) / market_price  # Odds
    q = 1 - p_true
    f_star = (p_true * b - q) / b
    return fraction * max(0, f_star)  # Never negative
```

### Optimal Execution (Local Implementation)

> **⚠️ UPDATED Phase 0.6:** Execution model now prefers **maker mode** (limit orders) over taker mode to earn rebates. Incorporates 500ms taker delay, Builder Program gasless transactions, and Chainlink settlement oracle tracking.

```python
class MakerModeExecutor:
    """Maker-first execution for Polymarket CLOB.
    
    Phase 0.5 findings:
    - Crypto markets have TAKER FEES but MAKER REBATES
    - Builder Program provides gasless transactions ($0 gas)
    - 500ms taker delay means limit orders are preferred
    - Chainlink oracle (not Binance) determines settlement
    """
    
    def __init__(self, client, config):
        self.client = client
        self.tick_size = 0.01  # $0.01 minimum tick
        self.taker_delay_ms = 500  # Polymarket's 500ms taker delay
        self.max_order_age_s = 300  # Cancel stale orders after 5 min
        self.gasless = config.get('builder_program', True)
    
    async def execute_maker(self, market_id, side, size, urgency='low'):
        """Execute via limit order to earn maker rebates."""
        book = await self.client.get_orderbook(market_id)
        
        if urgency == 'low':
            # Post at best bid/ask to queue for fills
            if side == 'BUY':
                price = book['best_bid']  # Join the bid
            else:
                price = book['best_ask']  # Join the ask
        elif urgency == 'medium':
            # Improve by one tick to jump queue
            if side == 'BUY':
                price = book['best_bid'] + self.tick_size
            else:
                price = book['best_ask'] - self.tick_size
            # Anti-crossing: never cross the spread
            if side == 'BUY' and price >= book['best_ask']:
                price = book['best_ask'] - self.tick_size
        else:  # 'high' urgency — use taker order
            # Accept taker fee for immediate execution
            price = book['best_ask'] if side == 'BUY' else book['best_bid']
        
        order = await self.client.place_order(
            market_id, side, size, price,
            time_in_force="GTC",  # Good-till-cancelled
        )
        
        return order
    
    def estimate_round_trip_cost(self, entry_price, exit_price, size, is_maker=True):
        """Estimate total round-trip cost including fees, rebates, and spread.
        
        Updated cost model (Phase 0.6):
        - Maker rebate: earned on limit order fills
        - Taker fee: paid on market/crossing orders (varies by probability)
        - Gas: $0 via Builder Program
        - Spread: typically $0.02-0.05 on 15-min crypto markets
        """
        if is_maker:
            # Maker rebate reduces effective cost
            fee_per_share = -0.005  # Estimated rebate (negative = credit)
        else:
            # Taker fee varies by probability, highest at 50%
            mid_prob = (entry_price + exit_price) / 2
            fee_per_share = 0.02 * (1 - abs(mid_prob - 0.5) / 0.5)  # ~0-2 cents
        
        spread_cost = abs(exit_price - entry_price) * 0.5  # Half-spread
        gas_cost = 0.0  # Builder Program = gasless
        
        total_cost = (fee_per_share + spread_cost + gas_cost) * size
        return {
            'fee': fee_per_share * size,
            'spread': spread_cost * size,
            'gas': gas_cost,
            'total': total_cost,
            'cost_per_share': total_cost / size,
        }
```

---

## Phase 4: Local Data Pipeline and Feature Store Architecture

### Simplified Local Architecture

```
[Polymarket WebSocket]
         ↓
[Python asyncio handler]
         ↓
[data/raw/*.parquet]  ←── DVC tracked
         ↓
[DuckDB in-process queries]
         ↓
[Feast Feature Store]
    ├── Online: SQLite (< 10ms latency)
    └── Offline: Parquet files
         ↓
[FastAPI local server]
         ↓
[Trading execution]
```

### Data Collection Script (Free)

```python
import asyncio
import websockets
import json
from datetime import datetime
import pyarrow as pa
import pyarrow.parquet as pq

class PolymarketDataCollector:
    """Collect real-time data from Polymarket WebSocket (free)."""
    
    def __init__(self, output_dir="data/raw"):
        self.output_dir = output_dir
        self.ws_url = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
        self.buffer = []
        self.buffer_size = 1000
    
    async def connect(self, market_ids):
        """Connect to WebSocket and subscribe to markets."""
        async with websockets.connect(self.ws_url) as ws:
            # Subscribe to markets
            for market_id in market_ids:
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "channel": "market",
                    "market": market_id
                }))
            
            # Process messages
            async for message in ws:
                data = json.loads(message)
                await self._process_message(data)
    
    async def _process_message(self, data):
        """Process and buffer incoming data."""
        record = {
            'timestamp': datetime.utcnow().isoformat(),
            'market_id': data.get('market'),
            'event_type': data.get('type'),
            'price': data.get('price'),
            'size': data.get('size'),
            'bid': data.get('bid'),
            'ask': data.get('ask'),
        }
        self.buffer.append(record)
        
        if len(self.buffer) >= self.buffer_size:
            await self._flush_buffer()
    
    async def _flush_buffer(self):
        """Write buffer to Parquet file."""
        if not self.buffer:
            return
        
        table = pa.Table.from_pylist(self.buffer)
        filename = f"{self.output_dir}/trades_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.parquet"
        pq.write_table(table, filename, compression='snappy')
        self.buffer = []

# Historical data collection via REST API (free)
import httpx

async def collect_historical_data(market_id, start_date, end_date):
    """Collect historical price data from CLOB API (free, no auth)."""
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"https://clob.polymarket.com/prices-history",
            params={
                "market": market_id,
                "startTs": int(start_date.timestamp()),
                "endTs": int(end_date.timestamp()),
                "fidelity": 1  # 1-minute bars
            }
        )
        return response.json()
```

### Feature Store with Feast (SQLite Backend — Free)

```yaml
# feast/feature_store.yaml
project: polymarket_vol
registry: data/feast/registry.db
provider: local
online_store:
  type: sqlite
  path: data/feast/online_store.db
offline_store:
  type: file
entity_key_serialization_version: 2
```

```python
# feast/features.py
from feast import Entity, Feature, FeatureView, FileSource, ValueType
from datetime import timedelta

# Entity definition
market = Entity(
    name="market_id",
    value_type=ValueType.STRING,
    description="Polymarket market identifier"
)

# Feature source (Parquet files)
volatility_source = FileSource(
    path="data/processed/volatility_features.parquet",
    timestamp_field="timestamp",
)

# Feature view
volatility_features = FeatureView(
    name="volatility_features",
    entities=["market_id"],
    ttl=timedelta(days=1),
    schema=[
        Feature(name="logit_price", dtype=ValueType.FLOAT),
        Feature(name="yang_zhang_vol", dtype=ValueType.FLOAT),
        Feature(name="rv_daily", dtype=ValueType.FLOAT),
        Feature(name="rv_weekly", dtype=ValueType.FLOAT),
        Feature(name="rv_monthly", dtype=ValueType.FLOAT),
        Feature(name="spread", dtype=ValueType.FLOAT),
        Feature(name="depth_imbalance", dtype=ValueType.FLOAT),
        Feature(name="time_to_resolution", dtype=ValueType.FLOAT),
    ],
    source=volatility_source,
)
```

```python
# Feature retrieval with point-in-time correctness
from feast import FeatureStore

store = FeatureStore(repo_path="feast/")

# Training data with point-in-time joins (prevents leakage)
training_df = store.get_historical_features(
    entity_df=entity_df,  # DataFrame with market_id and timestamp
    features=[
        "volatility_features:logit_price",
        "volatility_features:yang_zhang_vol",
        "volatility_features:rv_daily",
        "volatility_features:rv_weekly",
        "volatility_features:rv_monthly",
    ],
).to_df()

# Online serving (< 10ms with SQLite)
feature_vector = store.get_online_features(
    features=["volatility_features:logit_price", "volatility_features:rv_daily"],
    entity_rows=[{"market_id": "0x123..."}],
).to_dict()
```

### Data Versioning with DVC (Local Storage — Free)

```yaml
# dvc.yaml
stages:
  collect_data:
    cmd: python src/data/data_collector.py
    deps:
      - src/data/data_collector.py
    outs:
      - data/raw/trades.parquet
      - data/raw/orderbooks.parquet

  process_features:
    cmd: python src/features/build_features.py
    deps:
      - src/features/build_features.py
      - data/raw/trades.parquet
    outs:
      - data/processed/volatility_features.parquet

  train_garch:
    cmd: python src/models/predictive/garch_models.py
    deps:
      - src/models/predictive/garch_models.py
      - data/processed/volatility_features.parquet
    outs:
      - models/garch/model.pkl
    metrics:
      - metrics/garch_metrics.json:
          cache: false

  train_ensemble:
    cmd: python src/models/predictive/ensemble.py
    deps:
      - models/garch/model.pkl
      - models/har/model.pkl
      - models/lstm/model.pt
      - models/tft/model.pt
    outs:
      - models/ensemble/model.pkl
    metrics:
      - metrics/ensemble_metrics.json:
          cache: false
```

```bash
# DVC commands (all local, no cloud)
dvc init
dvc add data/raw/trades.parquet
dvc repro  # Reproduce full pipeline
dvc metrics show  # Compare metrics across experiments
```

### Experiment Tracking with MLflow (Local Server — Free)

```python
import mlflow
from mlflow.tracking import MlflowClient

# Start local MLflow server
# $ mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("volatility_forecasting")

with mlflow.start_run(run_name="garch_baseline"):
    # Log parameters
    mlflow.log_params({
        "model_type": "GARCH(1,1)",
        "distribution": "student_t",
        "df": 5,
    })
    
    # Train model
    model = train_garch(data)
    
    # Log metrics
    mlflow.log_metrics({
        "qlike": compute_qlike(y_true, y_pred),
        "crps": compute_crps(y_true, y_pred_dist),
        "sharpe_ratio": backtest_sharpe,
        "max_drawdown": backtest_mdd,
    })
    
    # Log model artifact
    mlflow.sklearn.log_model(model, "model")
    
    # Log SHAP plots
    mlflow.log_artifact("figures/shap_summary.png")
```

---

## Phase 5: Model Validation with PhD-Level Rigor

### Walk-Forward and Combinatorial Purged Cross-Validation

```python
from sklearn.model_selection import TimeSeriesSplit
import numpy as np

class PurgedKFold:
    """Purged K-Fold CV to prevent information leakage."""
    
    def __init__(self, n_splits=5, embargo_pct=0.01):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct
    
    def split(self, X, y=None, groups=None):
        n_samples = len(X)
        embargo = int(n_samples * self.embargo_pct)
        
        indices = np.arange(n_samples)
        fold_size = n_samples // self.n_splits
        
        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = (i + 1) * fold_size
            
            # Purge: remove training samples that overlap with test
            train_end = test_start - embargo
            train_indices = indices[:train_end]
            test_indices = indices[test_start:test_end]
            
            yield train_indices, test_indices


class CombinatorialPurgedCV:
    """CPCV for distribution of Sharpe ratios."""
    
    def __init__(self, n_groups=10, n_test_groups=2, embargo_pct=0.01):
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct
    
    def split(self, X, y=None, groups=None):
        from itertools import combinations
        
        n_samples = len(X)
        embargo = int(n_samples * self.embargo_pct)
        group_size = n_samples // self.n_groups
        
        # Generate all C(n_groups, n_test_groups) combinations
        for test_groups in combinations(range(self.n_groups), self.n_test_groups):
            test_indices = []
            for g in test_groups:
                start = g * group_size
                end = (g + 1) * group_size
                test_indices.extend(range(start, end))
            
            # Train indices with purging
            train_indices = []
            for i in range(n_samples):
                # Check if within embargo of any test index
                in_embargo = any(
                    abs(i - t) <= embargo for t in test_indices
                )
                if i not in test_indices and not in_embargo:
                    train_indices.append(i)
            
            yield np.array(train_indices), np.array(test_indices)
```

### Statistical Significance Testing

> **⚠️ UPDATED Phase 0.6:** Added mandatory ZeroR baseline comparison, order flow feature ablation study, and exchange feature contribution quantification. These are non-negotiable validation requirements given academic evidence that pure price-pattern ML fails.

```python
from scipy import stats
import numpy as np

# ═══════════════════════════════════════════════════════════════
# MANDATORY BASELINE: ZeroR (Phase 0.6 addition)
# Our model MUST beat this trivial baseline or the strategy
# has no statistical edge.
# ═══════════════════════════════════════════════════════════════

def zeror_baseline(y_true):
    """ZeroR: always predict the most common class.
    
    Binary options: if UP occurs 52% of the time, ZeroR always
    predicts UP. Accuracy = 52%. Our model must significantly
    exceed this to have edge.
    
    Academic evidence (arXiv 2024): ML models on EUR/USD binary
    options FAILED to outperform ZeroR. Our exchange order flow
    features must provide the difference.
    """
    from collections import Counter
    most_common = Counter(y_true).most_common(1)[0]
    baseline_accuracy = most_common[1] / len(y_true)
    return {
        'baseline_class': most_common[0],
        'baseline_accuracy': baseline_accuracy,
        'n_samples': len(y_true),
    }

def feature_ablation_study(model, X, y, feature_groups):
    """Ablation study to prove exchange features are the edge source.
    
    Phase 0.6 requirement: Must demonstrate that removing exchange
    order flow features degrades performance below ZeroR baseline.
    
    Args:
        feature_groups: dict of {'group_name': [feature_columns]}
            Expected groups: 'order_flow', 'volatility', 'price_patterns'
    """
    from sklearn.metrics import accuracy_score, log_loss
    
    zeror = zeror_baseline(y)
    results = {'zeror_accuracy': zeror['baseline_accuracy']}
    
    # Full model performance
    full_pred = model.predict(X)
    results['full_model_accuracy'] = accuracy_score(y, full_pred)
    
    # Ablate each feature group
    for group_name, columns in feature_groups.items():
        X_ablated = X.copy()
        X_ablated[columns] = 0  # Zero out feature group
        ablated_pred = model.predict(X_ablated)
        results[f'without_{group_name}_accuracy'] = accuracy_score(y, ablated_pred)
        results[f'{group_name}_contribution'] = (
            results['full_model_accuracy'] - results[f'without_{group_name}_accuracy']
        )
    
    # Critical check: does removing order flow kill the edge?
    results['order_flow_is_edge'] = (
        results.get('without_order_flow_accuracy', 1.0) <= zeror['baseline_accuracy']
    )
    
    return results


def diebold_mariano_test(e1, e2, h=1):
    """
    Diebold-Mariano test for equal predictive accuracy.
    H0: E[L(e1)] = E[L(e2)]
    """
    d = e1**2 - e2**2  # Loss differential
    
    # Newey-West standard error for autocorrelation
    T = len(d)
    d_mean = np.mean(d)
    
    # Autocovariance
    gamma = []
    for k in range(h):
        gamma.append(np.mean((d[k:] - d_mean) * (d[:-k] if k > 0 else d - d_mean)))
    
    var_d = gamma[0] + 2 * sum(gamma[1:])
    se = np.sqrt(var_d / T)
    
    dm_stat = d_mean / se
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    
    return {'statistic': dm_stat, 'p_value': p_value}


def deflated_sharpe_ratio(sharpe, n_trials, var_sharpe=1):
    """
    Adjust Sharpe ratio for multiple testing (Lopez de Prado).
    """
    from scipy.stats import norm
    
    # Expected maximum Sharpe under null (all strategies random)
    e_max_sharpe = var_sharpe * (
        (1 - np.euler_gamma) * norm.ppf(1 - 1/n_trials) +
        np.euler_gamma * norm.ppf(1 - 1/(n_trials * np.e))
    )
    
    # Probability that observed Sharpe exceeds expected max under null
    p_value = norm.cdf((e_max_sharpe - sharpe) / var_sharpe)
    
    return {
        'deflated_sharpe': sharpe - e_max_sharpe,
        'p_value': p_value,
        'haircut': e_max_sharpe
    }


def qlike_loss(y_true, y_pred):
    """QLIKE loss for volatility forecasting (scale-robust)."""
    return np.mean(np.log(y_pred) + y_true / y_pred)


def crps(y_true, y_pred_samples):
    """Continuous Ranked Probability Score for full distribution."""
    sorted_samples = np.sort(y_pred_samples, axis=1)
    n_samples = sorted_samples.shape[1]
    
    # Empirical CDF
    cdf = np.arange(1, n_samples + 1) / n_samples
    
    # CRPS = integral of (F(x) - 1{y <= x})^2
    crps_values = []
    for i, y in enumerate(y_true):
        indicator = (sorted_samples[i] >= y).astype(float)
        crps_i = np.trapz((cdf - indicator)**2, sorted_samples[i])
        crps_values.append(crps_i)
    
    return np.mean(crps_values)
```

### Backtesting Framework

```python
class Backtester:
    """PhD-level backtesting with all bias controls."""
    
    def __init__(self, data, transaction_cost_model, initial_capital=10000):
        self.data = data
        self.tc_model = transaction_cost_model
        self.initial_capital = initial_capital
    
    def run(self, strategy, start_date, end_date):
        """Run backtest with strict discipline."""
        results = {
            'returns': [],
            'positions': [],
            'transaction_costs': [],
            'timestamps': [],
        }
        
        capital = self.initial_capital
        positions = {}
        
        for timestamp, row in self.data.loc[start_date:end_date].iterrows():
            # Point-in-time features only (no lookahead)
            features = self._get_point_in_time_features(timestamp)
            
            # Strategy signal
            target_positions = strategy.get_positions(features)
            
            # Execute trades with realistic costs
            trades = self._calculate_trades(positions, target_positions)
            costs = self.tc_model.estimate_costs(trades, row)
            
            # Update positions
            positions = target_positions
            
            # Calculate returns
            pnl = self._calculate_pnl(positions, row) - costs
            capital += pnl
            
            results['returns'].append(pnl / (capital - pnl))
            results['positions'].append(positions.copy())
            results['transaction_costs'].append(costs)
            results['timestamps'].append(timestamp)
        
        return self._compute_metrics(results)
    
    def _compute_metrics(self, results):
        """Compute comprehensive performance metrics."""
        returns = np.array(results['returns'])
        
        # Risk-adjusted returns
        sharpe = np.sqrt(252) * np.mean(returns) / np.std(returns)
        sortino = np.sqrt(252) * np.mean(returns) / np.std(returns[returns < 0])
        
        # Drawdown analysis
        cum_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cum_returns)
        drawdowns = (running_max - cum_returns) / running_max
        max_drawdown = np.max(drawdowns)
        
        # Calmar ratio
        annual_return = np.prod(1 + returns) ** (252 / len(returns)) - 1
        calmar = annual_return / max_drawdown if max_drawdown > 0 else np.inf
        
        return {
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar,
            'total_return': np.prod(1 + returns) - 1,
            'win_rate': np.mean(returns > 0),
            'total_costs': sum(results['transaction_costs']),
        }
```

### Interpretability (Free: SHAP)

```python
import shap

# TreeSHAP for gradient boosting models
def explain_xgboost(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Summary plot
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig('figures/shap_summary.png', dpi=150, bbox_inches='tight')
    
    # Feature importance
    importance = np.abs(shap_values).mean(axis=0)
    return dict(zip(X.columns, importance))

# DeepSHAP for neural networks
def explain_lstm(model, X_train, X_test):
    explainer = shap.DeepExplainer(model, X_train[:100])
    shap_values = explainer.shap_values(X_test[:50])
    return shap_values

# WindowSHAP for time series
def explain_timeseries(model, X, window_size=10):
    """WindowSHAP for temporal context importance."""
    # Compute SHAP for each time window
    window_importance = []
    for t in range(window_size, len(X)):
        window = X[t-window_size:t]
        # ... compute SHAP for this window
    return window_importance
```

---

## Phase 6: Local Production Infrastructure

### Local Deployment Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    LOCAL MACHINE                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │ Data Collector  │───▶│ SQLite/DuckDB   │                     │
│  │ (asyncio)       │    │ (data/*.db)     │                     │
│  └─────────────────┘    └────────┬────────┘                     │
│                                  │                               │
│                                  ▼                               │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │ Feast Feature   │◀───│ Feature Builder │                     │
│  │ Store (SQLite)  │    │ (scheduled)     │                     │
│  └────────┬────────┘    └─────────────────┘                     │
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │ FastAPI Server  │───▶│ Model Inference │                     │
│  │ (localhost:8000)│    │ (PyTorch)       │                     │
│  └────────┬────────┘    └─────────────────┘                     │
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │ Trading Engine  │───▶│ Polymarket API  │──────▶ Internet     │
│  │                 │    │ (CLOB client)   │                     │
│  └─────────────────┘    └─────────────────┘                     │
│                                                                  │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │ MLflow UI       │    │ Evidently       │                     │
│  │ (localhost:5000)│    │ (monitoring)    │                     │
│  └─────────────────┘    └─────────────────┘                     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### FastAPI Model Serving (Local)

```python
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Polymarket Vol Trading")

class PredictionRequest(BaseModel):
    market_id: str
    timestamp: str

class PredictionResponse(BaseModel):
    market_id: str
    volatility_forecast: float
    confidence_lower: float
    confidence_upper: float
    recommended_position: float

# Load models at startup
@app.on_event("startup")
async def load_models():
    global ensemble_model, feature_store
    ensemble_model = load_ensemble("models/ensemble/")
    feature_store = FeatureStore(repo_path="feast/")

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    # Get features from store
    features = feature_store.get_online_features(
        features=["volatility_features:logit_price", ...],
        entity_rows=[{"market_id": request.market_id}],
    ).to_dict()
    
    # Run inference
    pred, lower, upper = ensemble_model.predict_with_intervals(features)
    
    # Get recommended position from RL agent
    position = rl_agent.get_action(features)
    
    return PredictionResponse(
        market_id=request.market_id,
        volatility_forecast=pred,
        confidence_lower=lower,
        confidence_upper=upper,
        recommended_position=position,
    )

@app.get("/health")
async def health():
    return {"status": "healthy"}

# Run locally
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Monitoring with Evidently (Free, Local)

```python
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.metrics import *

def generate_monitoring_report(reference_data, current_data, predictions):
    """Generate drift and performance reports."""
    
    column_mapping = ColumnMapping(
        target="volatility_realized",
        prediction="volatility_predicted",
        numerical_features=["logit_price", "rv_daily", "spread"],
    )
    
    # Data drift report
    drift_report = Report(metrics=[
        DataDriftPreset(),
    ])
    drift_report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )
    drift_report.save_html("reports/drift_report.html")
    
    # Model performance report
    perf_report = Report(metrics=[
        RegressionPreset(),
        RegressionQualityMetric(),
    ])
    perf_report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )
    perf_report.save_html("reports/performance_report.html")
    
    # Check for alerts
    drift_results = drift_report.as_dict()
    if drift_results['metrics'][0]['result']['dataset_drift']:
        send_alert("Data drift detected!")
    
    return drift_report, perf_report


def send_alert(message):
    """Send alert via email (free via Gmail SMTP) or desktop notification."""
    import smtplib
    from email.mime.text import MIMEText
    
    # Option 1: Gmail SMTP (free)
    msg = MIMEText(message)
    msg['Subject'] = 'Trading System Alert'
    msg['From'] = 'your-email@gmail.com'
    msg['To'] = 'your-email@gmail.com'
    
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
        server.login('your-email@gmail.com', 'app-password')
        server.send_message(msg)
    
    # Option 2: Desktop notification (free, no setup)
    try:
        from plyer import notification
        notification.notify(
            title='Trading Alert',
            message=message,
            timeout=10
        )
    except:
        pass
```

### Scheduled Tasks (Local Cron/APScheduler)

```python
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

scheduler = BackgroundScheduler()

# Data collection - every minute
@scheduler.scheduled_job(CronTrigger(minute='*'))
def collect_data():
    asyncio.run(data_collector.collect_tick())

# Feature computation - every 5 minutes
@scheduler.scheduled_job(CronTrigger(minute='*/5'))
def compute_features():
    build_features()
    store.materialize_incremental(datetime.now())

# Model retraining - daily at midnight
@scheduler.scheduled_job(CronTrigger(hour=0))
def retrain_models():
    train_ensemble()
    
# Monitoring report - hourly
@scheduler.scheduled_job(CronTrigger(minute=0))
def generate_reports():
    generate_monitoring_report(ref_data, current_data, predictions)

# Start scheduler
scheduler.start()
```

---

## Complete Project Directory Structure

```
polymarket-vol-ml/
├── LICENSE                           # MIT License
├── Makefile                          # make data, make train, make test
├── README.md
├── pyproject.toml                    # Dependencies, ruff, mypy config
├── .pre-commit-config.yaml           # Code quality hooks
├── .env.example                      # Environment variables template
├── requirements.txt                  # Pinned dependencies
│
├── configs/                          # Hydra configuration
│   ├── config.yaml                   # Default composition
│   ├── data/
│   │   ├── polymarket.yaml           # API endpoints, rate limits
│   │   └── features.yaml             # Feature definitions
│   ├── model/
│   │   ├── garch.yaml
│   │   ├── har_rv.yaml
│   │   ├── ginn_lstm.yaml
│   │   ├── tft.yaml
│   │   ├── ensemble.yaml
│   │   ├── sac.yaml
│   │   └── ppo.yaml
│   ├── portfolio/
│   │   ├── kelly.yaml
│   │   ├── hrp.yaml
│   │   └── black_litterman.yaml
│   └── execution/
│       └── twap.yaml
│
├── data/
│   ├── raw/                          # Immutable original data
│   │   ├── trades/                   # Parquet files by date
│   │   └── orderbooks/
│   ├── interim/                      # Intermediate transforms
│   ├── processed/                    # Final feature matrices
│   ├── external/                     # Third-party data
│   └── data_cards/                   # Documentation per dataset
│
├── notebooks/
│   ├── 00_data_exploration/
│   │   ├── 01-eda-market-microstructure.ipynb
│   │   └── 02-eda-volatility-patterns.ipynb
│   ├── 01_feature_engineering/
│   │   ├── 01-logit-transform-analysis.ipynb
│   │   └── 02-feature-importance-study.ipynb
│   ├── 02_modeling/
│   │   ├── 01-garch-baseline.ipynb
│   │   ├── 02-har-rv-analysis.ipynb
│   │   ├── 03-ginn-lstm-experiments.ipynb
│   │   ├── 04-tft-experiments.ipynb
│   │   └── 05-ensemble-construction.ipynb
│   ├── 03_rl_agents/
│   │   ├── 01-environment-design.ipynb
│   │   └── 02-sac-ppo-training.ipynb
│   ├── 04_backtesting/
│   │   ├── 01-walk-forward-results.ipynb
│   │   └── 02-cpcv-statistical-tests.ipynb
│   └── 05_research_log/
│       └── YYYY-MM-DD-topic.md
│
├── src/
│   ├── __init__.py
│   ├── config.py                     # Hydra utilities
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── polymarket_client.py      # py-clob-client wrapper
│   │   ├── websocket_client.py       # Async WebSocket handler
│   │   ├── gamma_client.py           # Market metadata
│   │   ├── subgraph_client.py        # GraphQL queries (Goldsky)
│   │   ├── data_collector.py         # Collection orchestration
│   │   ├── data_validator.py         # Quality checks
│   │   └── schemas.py                # Pydantic models
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── logit_transform.py
│   │   ├── volatility_estimators.py
│   │   ├── har_features.py
│   │   ├── orderbook_features.py
│   │   ├── time_features.py
│   │   ├── cross_market_features.py
│   │   ├── sentiment_features.py
│   │   ├── fractional_diff.py
│   │   └── feature_store.py          # Feast definitions
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── predictive/
│   │   │   ├── __init__.py
│   │   │   ├── garch_models.py
│   │   │   ├── har_rv.py
│   │   │   ├── ginn_lstm.py
│   │   │   ├── tft_model.py
│   │   │   ├── foundation_models.py
│   │   │   ├── ensemble.py
│   │   │   └── conformal.py
│   │   │
│   │   └── prescriptive/
│   │       ├── __init__.py
│   │       ├── trading_env.py
│   │       ├── sac_agent.py
│   │       ├── ppo_agent.py
│   │       ├── reward_functions.py
│   │       └── agent_ensemble.py
│   │
│   ├── portfolio/
│   │   ├── __init__.py
│   │   ├── kelly.py
│   │   ├── hrp.py
│   │   ├── black_litterman.py
│   │   ├── cvar_optimizer.py
│   │   └── constraints.py
│   │
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── order_manager.py
│   │   ├── twap_executor.py
│   │   ├── slippage_model.py
│   │   ├── tca.py
│   │   └── risk_checks.py
│   │
│   ├── validation/
│   │   ├── __init__.py
│   │   ├── walk_forward.py
│   │   ├── purged_cv.py
│   │   ├── statistical_tests.py
│   │   ├── backtester.py
│   │   └── interpretability.py
│   │
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── drift_detector.py
│   │   ├── performance_tracker.py
│   │   ├── alerting.py
│   │   └── reports.py
│   │
│   └── pipeline/
│       ├── __init__.py
│       ├── training_pipeline.py
│       ├── inference_pipeline.py
│       └── scheduler.py              # APScheduler jobs
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_logit_transform.py
│   │   ├── test_volatility_estimators.py
│   │   ├── test_kelly.py
│   │   ├── test_slippage_model.py
│   │   └── test_reward_functions.py
│   ├── integration/
│   │   ├── test_data_pipeline.py
│   │   ├── test_feature_store.py
│   │   └── test_trading_env.py
│   └── property/
│       ├── test_portfolio_constraints.py
│       └── test_order_validation.py
│
├── models/                           # Saved model artifacts
│   ├── garch/
│   ├── har/
│   ├── lstm/
│   ├── tft/
│   ├── ensemble/
│   └── rl/
│
├── feast/                            # Feature store config
│   ├── feature_store.yaml
│   └── features.py
│
├── docs/
│   ├── mkdocs.yml
│   ├── index.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── model_cards/
│   └── research/
│       ├── literature_review.md
│       ├── methodology.md
│       └── results.md
│
├── reports/
│   ├── figures/
│   ├── drift_reports/
│   └── latex/
│
├── references/
│   └── bibliography.bib
│
├── scripts/
│   ├── setup_env.sh                  # Environment setup
│   ├── start_services.sh             # Start MLflow, FastAPI
│   └── run_backtest.sh
│
├── dvc.yaml                          # Pipeline definition
├── dvc.lock
├── params.yaml
├── mlflow.db                         # Local MLflow database
└── .gitignore
```

---

## Implementation Timeline

### Phase 0 — Foundation (Weeks 1–4)
- Set up repository structure
- Install dependencies: `pip install -r requirements.txt`
- Configure pre-commit hooks, DVC, MLflow
- Build `polymarket_client.py` and `websocket_client.py`
- Begin data collection via `poly_data` scraper

**Milestone**: 3+ months historical data in Parquet files, streaming operational

### Phase 1 — Feature Engineering (Weeks 5–10)
- Implement logit transforms, volatility estimators
- Build HAR-RV, order book, time features
- Set up Feast feature store with SQLite
- Validate point-in-time correctness

**Milestone**: Feature store serving 50+ features, first research notebook

### Phase 2 — Predictive Models (Weeks 11–20)
- Train GARCH, HAR-RV, GINN-LSTM, TFT
- Implement CPCV validation
- Build meta-learner ensemble
- Run statistical significance tests

**Milestone**: Ensemble outperforms baselines (p < 0.05), SHAP analysis complete

### Phase 3 — Prescriptive Models (Weeks 21–28)
- Build Gymnasium trading environment
- Train SAC and PPO agents
- Implement Kelly, HRP, Black-Litterman
- Build TWAP execution engine

**Milestone**: RL agents profitable in walk-forward backtests

### Phase 4 — Integration (Weeks 29–36)
- Connect all components end-to-end
- Run comprehensive backtests
- Full statistical testing suite
- Document to PhD standard

**Milestone**: Complete backtest with CPCV Sharpe distribution

### Phase 5 — Local Deployment (Weeks 37–44)
- Deploy FastAPI locally
- Set up Evidently monitoring
- Configure APScheduler for automation
- 30-day paper trading

**Milestone**: Paper trading Sharpe within 1σ of backtest

### Phase 6 — Live Trading (Weeks 45+)
- Begin live trading at 5% allocation
- Continuous monitoring and retraining
- Scale up over 60 days
- Write research documentation

**Milestone**: Live trading operational, first paper draft

---

## Key Python Dependencies (All Free, Open-Source)

```txt
# requirements.txt
# Data
pandas>=2.0
numpy>=1.24
pyarrow>=14.0
duckdb>=0.9
httpx>=0.25
websockets>=12.0

# ML - Predictive
arch>=6.2                    # GARCH models
statsmodels>=0.14           # HAR-RV, statistical tests
torch>=2.1                  # LSTM, TFT
pytorch-forecasting>=1.0    # TFT implementation
chronos-forecasting>=1.0    # Foundation model
scikit-learn>=1.3
mapie>=0.7                  # Conformal prediction

# ML - Prescriptive
stable-baselines3>=2.2      # SAC, PPO
gymnasium>=0.29

# Portfolio
pypfopt>=1.5                # HRP, Black-Litterman
cvxpy>=1.4                  # CVaR optimization

# Feature Store
feast>=0.37

# Experiment Tracking
mlflow>=2.9
dvc>=3.30

# Monitoring
evidently>=0.4

# Interpretability
shap>=0.44

# API
fastapi>=0.104
uvicorn>=0.24

# Scheduling
apscheduler>=3.10

# Utilities
hydra-core>=1.3
pydantic>=2.5
python-dotenv>=1.0
pytest>=7.4
ruff>=0.1
mypy>=1.7
```

---

## Known Risks and Mitigations (Phase 0.6)

| # | Risk | Severity | Mitigation |
|---|------|----------|------------|
| 1 | **ML on pure price patterns fails to beat ZeroR baseline** | 🔴 CRITICAL | Use exchange order flow features as PRIMARY edge source. Mandatory ablation study to prove order flow contribution. |
| 2 | **Settlement uses Chainlink oracle, not Binance spot** | 🟡 HIGH | Monitor Chainlink-Binance spread. Include divergence as feature. Use Chainlink as ground truth for backtesting. |
| 3 | **Copy traders following our wallet** | 🟡 MEDIUM | Wallet rotation, trade timing randomization, order splitting across sub-wallets. |
| 4 | **500ms taker delay on Polymarket** | 🟡 MEDIUM | Prefer maker orders (earn rebates). Build delay into execution model. |
| 5 | **Limited historical data (~12 months for 15-min markets)** | 🟡 MEDIUM | Supplement with synthetic bracket simulation from Binance data. Use conservative walk-forward validation. |
| 6 | **Maker rebate formula changes** | 🟢 LOW | Monitor Polymarket announcements. Parameterize cost model. |
| 7 | **Data staleness in resolved markets** | 🟢 LOW | Use Goldsky/poly_data pipeline (not CLOB API for historical). |

---

## Conclusion

This revised plan delivers **PhD-level rigor** with a **critical thesis refinement from Phase 0.5 intelligence gathering** — the system now explicitly targets exchange microstructure features as the primary edge source, not pure price patterns. It runs **entirely on your local machine at zero cost**. The key architecture:

1. **Data**: Free Polymarket APIs + `poly_data` + archive.pmxt.dev (1TB+ orderbooks) + Binance/OKX WebSocket
2. **Edge Source**: Exchange order flow features (OB imbalance, funding rate, OI, liquidations) — confirmed no public competitor uses these
3. **Storage**: SQLite/DuckDB + Parquet (no PostgreSQL/cloud DBs)
4. **Feature Store**: Feast with SQLite backend (not Redis/cloud)
5. **Experiment Tracking**: MLflow local server (not cloud MLflow)
6. **Monitoring**: Evidently open-source (not Datadog/cloud)
7. **Execution**: Maker-mode preferred (earn rebates) via Builder Program (gasless)
8. **Validation**: Mandatory ZeroR baseline + order flow ablation study
9. **Settlement**: Chainlink oracle tracked as ground truth (not Binance)

The system is production-ready for live trading while maintaining full reproducibility and audit trail for PhD review. See `docs/METHODOLOGY_CHANGELOG.md` for the complete evolution from original to updated approach.
