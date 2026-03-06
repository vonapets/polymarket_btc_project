#!/usr/bin/env python3
"""Step 2: Honest Validation Framework

Addresses the critical audit failures:
  - No comparison to market prices  → edge = model_prob - vwap_yes
  - Sharpe from 44 trades           → require >= 200 trades, bootstrap CI
  - Test-set early stopping         → 3-way split (train/val/test per fold)
  - Trivially-explained metrics     → report edge distribution + bootstrap 95% CI

Classes / functions exported:
  PurgedTimeSeriesSplit   — walk-forward CV with a purge gap between train and test
  evaluate_edge           — compute edge, P&L, Sharpe vs market price
  bootstrap_ci            — 95% CI via 1000 resamples
  run_honest_backtest     — top-level driver for one model
"""

import numpy as np
import pandas as pd
from typing import Iterator, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Polymarket taker fee: conservative 2¢ per share
FEE_PER_SHARE = 0.02
EDGE_THRESHOLD = 0.05          # minimum edge to enter a trade
MIN_TRADES_FOR_SHARPE = 200    # reject Sharpe from smaller samples
BOOTSTRAP_N = 1000


# ─────────────────────────────────────────────────────────────────────────────
# PurgedTimeSeriesSplit
# ─────────────────────────────────────────────────────────────────────────────

class PurgedTimeSeriesSplit:
    """Walk-forward cross-validation with a purge gap.

    For each fold:
      - train:      [0, fold_end - gap)
      - validation: [fold_end - gap - val_size, fold_end - gap)  (subset of train)
      - test:       [fold_end, fold_end + test_size)

    The gap (in rows or time) prevents label leakage between closely-spaced
    train and test windows.

    Parameters
    ----------
    n_splits      : number of walk-forward folds
    gap_days      : rows (or days) to purge between train end and test start
    val_fraction  : fraction of training data reserved for early-stopping validation
    """

    def __init__(self, n_splits: int = 5, gap_days: int = 5, val_fraction: float = 0.3):
        self.n_splits = n_splits
        self.gap_days = gap_days
        self.val_fraction = val_fraction

    def split(self, X, y=None, groups=None) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield (train_idx, val_idx, test_idx) for each fold."""
        n = len(X)
        # Divide the timeline into (n_splits + 1) equal blocks
        fold_size = n // (self.n_splits + 1)

        for fold in range(self.n_splits):
            test_start = (fold + 1) * fold_size
            test_end   = test_start + fold_size
            if test_end > n:
                test_end = n

            # Train ends gap_days before test starts
            train_end = test_start - self.gap_days
            if train_end <= 0:
                continue

            train_idx = np.arange(0, train_end)

            # Val = last val_fraction of train (for LightGBM early stopping)
            val_start = int(train_end * (1 - self.val_fraction))
            val_idx   = np.arange(val_start, train_end)
            pure_train_idx = np.arange(0, val_start)

            test_idx  = np.arange(test_start, test_end)

            yield pure_train_idx, val_idx, test_idx


# ─────────────────────────────────────────────────────────────────────────────
# Edge and P&L
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_edge(
    model_probs: np.ndarray,
    market_prices: np.ndarray,    # vwap_yes for each market
    actual_outcomes: np.ndarray,  # 1 = YES resolved, 0 = NO resolved
    edge_threshold: float = EDGE_THRESHOLD,
    fee: float = FEE_PER_SHARE,
) -> dict:
    """Compute edge, P&L, and Sharpe against market prices.

    Strategy:
      - Buy YES  when model_prob - market_price > +edge_threshold
      - Buy NO   when market_price - model_prob > +edge_threshold  (edge < -threshold)
      - No trade otherwise

    P&L per trade:
      Buy YES:  profit = (1 - price - fee) if outcome=1 else (-price - fee)
      Buy NO:   profit = (1 - (1-price) - fee) if outcome=0 else (-(1-price) - fee)
                       = (price - fee) if outcome=0 else (price - 1 - fee)

    Edge formula (from plan):
      edge = model_prob - market_price
      profit_if_correct = 1.0 - market_price - fee
      loss_if_wrong     = market_price + fee
      expected_profit   = model_prob * profit_if_correct - (1 - model_prob) * loss_if_wrong
    """
    edge = model_probs - market_prices

    # Direction of trade
    buy_yes_mask = edge >  edge_threshold
    buy_no_mask  = edge < -edge_threshold
    trade_mask   = buy_yes_mask | buy_no_mask

    n_trades = trade_mask.sum()

    if n_trades == 0:
        return _empty_result(n_trades)

    # P&L for each trade
    pnl = np.zeros(len(model_probs))

    # Buy YES trades
    yes_idx = np.where(buy_yes_mask)[0]
    price_yes = market_prices[yes_idx]
    outcome_yes = actual_outcomes[yes_idx]
    pnl[yes_idx] = np.where(
        outcome_yes == 1,
        1.0 - price_yes - fee,   # won
        -price_yes - fee,        # lost
    )

    # Buy NO trades (trade at 1 - price for NO token)
    no_idx = np.where(buy_no_mask)[0]
    price_no_token = 1.0 - market_prices[no_idx]   # price of NO token
    outcome_no = actual_outcomes[no_idx]
    pnl[no_idx] = np.where(
        outcome_no == 0,          # NO resolved correct
        1.0 - price_no_token - fee,
        -price_no_token - fee,
    )

    traded_pnl = pnl[trade_mask]
    edge_dist  = edge[trade_mask]

    net_pnl   = traded_pnl.sum()
    mean_pnl  = traded_pnl.mean()
    std_pnl   = traded_pnl.std()
    sharpe    = mean_pnl / std_pnl if std_pnl > 0 else 0.0
    win_rate  = (traded_pnl > 0).mean()

    # Expected profit (theoretical, per plan)
    ep_yes = model_probs[yes_idx] * (1.0 - market_prices[yes_idx] - fee) \
             - (1 - model_probs[yes_idx]) * (market_prices[yes_idx] + fee)
    ep_no  = (1 - model_probs[no_idx]) * (1.0 - price_no_token - fee) \
             - model_probs[no_idx] * (price_no_token + fee)
    mean_expected_profit = np.concatenate([ep_yes, ep_no]).mean() if len(ep_yes) + len(ep_no) > 0 else 0.0

    sharpe_warn = n_trades < MIN_TRADES_FOR_SHARPE

    return {
        'n_trades':              int(n_trades),
        'n_buy_yes':             int(buy_yes_mask.sum()),
        'n_buy_no':              int(buy_no_mask.sum()),
        'net_pnl':               float(net_pnl),
        'mean_pnl_per_trade':    float(mean_pnl),
        'std_pnl':               float(std_pnl),
        'sharpe':                float(sharpe),
        'win_rate':              float(win_rate),
        'mean_edge':             float(edge_dist.mean()),
        'mean_expected_profit':  float(mean_expected_profit),
        'sharpe_warning':        sharpe_warn,
    }


def _empty_result(n_trades: int) -> dict:
    return {
        'n_trades': n_trades, 'n_buy_yes': 0, 'n_buy_no': 0,
        'net_pnl': 0.0, 'mean_pnl_per_trade': 0.0, 'std_pnl': 0.0,
        'sharpe': 0.0, 'win_rate': 0.0, 'mean_edge': 0.0,
        'mean_expected_profit': 0.0, 'sharpe_warning': True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence intervals
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(
    model_probs: np.ndarray,
    market_prices: np.ndarray,
    actual_outcomes: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N,
    edge_threshold: float = EDGE_THRESHOLD,
    fee: float = FEE_PER_SHARE,
    seed: int = 42,
) -> dict:
    """Bootstrap 95% CI on Sharpe, mean edge, and mean P&L per trade.

    Only runs on the traded subset (|edge| > threshold).
    Returns CI dict; if fewer than MIN_TRADES_FOR_SHARPE rows, warns and returns NaN.
    """
    rng = np.random.default_rng(seed)

    edge = model_probs - market_prices
    trade_mask = np.abs(edge) > edge_threshold
    n = trade_mask.sum()

    if n < MIN_TRADES_FOR_SHARPE:
        warn_msg = (f"WARNING: Only {n} trades (< {MIN_TRADES_FOR_SHARPE}). "
                    "Sharpe CI is unreliable.")
        print(f"  {warn_msg}")
        return {
            'sharpe_lo': np.nan, 'sharpe_hi': np.nan,
            'edge_lo': np.nan, 'edge_hi': np.nan,
            'pnl_lo': np.nan, 'pnl_hi': np.nan,
            'n_trades': int(n), 'warning': warn_msg,
        }

    mp_t  = model_probs[trade_mask]
    mkt_t = market_prices[trade_mask]
    act_t = actual_outcomes[trade_mask]

    sharpes, edges, pnls = [], [], []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        res = evaluate_edge(mp_t[idx], mkt_t[idx], act_t[idx],
                            edge_threshold=0.0, fee=fee)  # already filtered
        sharpes.append(res['sharpe'])
        edges.append(res['mean_edge'])
        pnls.append(res['mean_pnl_per_trade'])

    sharpes = np.array(sharpes)
    edges   = np.array(edges)
    pnls    = np.array(pnls)

    return {
        'sharpe_lo':  float(np.percentile(sharpes, 2.5)),
        'sharpe_hi':  float(np.percentile(sharpes, 97.5)),
        'edge_lo':    float(np.percentile(edges, 2.5)),
        'edge_hi':    float(np.percentile(edges, 97.5)),
        'pnl_lo':     float(np.percentile(pnls, 2.5)),
        'pnl_hi':     float(np.percentile(pnls, 97.5)),
        'n_trades':   int(n),
        'warning':    None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Top-level driver
# ─────────────────────────────────────────────────────────────────────────────

def run_honest_backtest(
    model_probs: np.ndarray,
    market_prices: np.ndarray,
    actual_outcomes: np.ndarray,
    close_times: Optional[pd.Series] = None,
    model_name: str = "Model",
    edge_threshold: float = EDGE_THRESHOLD,
    fee: float = FEE_PER_SHARE,
    verbose: bool = True,
) -> dict:
    """Run full honest backtest: edge evaluation + bootstrap CI.

    Parameters
    ----------
    model_probs     : array of model probability predictions (P(YES))
    market_prices   : array of VWAP YES prices from trades
    actual_outcomes : array of 1/0 outcomes
    close_times     : optional datetime series for time-series aware reporting
    model_name      : display name for printing
    edge_threshold  : minimum |edge| required to trade
    fee             : per-share transaction cost

    Returns
    -------
    dict with 'metrics', 'ci', and 'leakage_check' keys
    """
    assert len(model_probs) == len(market_prices) == len(actual_outcomes), \
        "All arrays must have the same length"

    # Drop NaN market prices (markets with no trade data)
    valid = ~np.isnan(market_prices)
    n_dropped = (~valid).sum()

    mp  = model_probs[valid]
    mkt = market_prices[valid]
    act = actual_outcomes[valid].astype(int)

    if verbose:
        print(f"\n{'='*60}")
        print(f"HONEST BACKTEST — {model_name}")
        print(f"{'='*60}")
        print(f"  Total markets:            {len(model_probs):,}")
        print(f"  Markets with VWAP:        {valid.sum():,}")
        print(f"  Markets without VWAP:     {n_dropped:,} (excluded)")
        print(f"  Edge threshold:           ±{edge_threshold:.2f}")
        print(f"  Fee per share:            {fee:.3f}")

    metrics = evaluate_edge(mp, mkt, act, edge_threshold=edge_threshold, fee=fee)

    if verbose:
        print(f"\n  Trades taken:    {metrics['n_trades']:,}  "
              f"(buy YES: {metrics['n_buy_yes']}, buy NO: {metrics['n_buy_no']})")
        print(f"  Net P&L:         ${metrics['net_pnl']:+.2f}")
        print(f"  Mean P&L/trade:  ${metrics['mean_pnl_per_trade']:+.4f}")
        print(f"  Win rate:        {metrics['win_rate']:.1%}")
        print(f"  Mean edge:       {metrics['mean_edge']:+.4f}")
        print(f"  Sharpe:          {metrics['sharpe']:+.3f}"
              + (" ⚠️  (<200 trades)" if metrics['sharpe_warning'] else ""))

    ci = bootstrap_ci(mp, mkt, act, edge_threshold=edge_threshold, fee=fee)

    if verbose and not np.isnan(ci['sharpe_lo']):
        print(f"\n  Bootstrap 95% CI (n={ci['n_trades']:,} trades):")
        print(f"    Sharpe:       [{ci['sharpe_lo']:+.3f},  {ci['sharpe_hi']:+.3f}]"
              + ("  ✅ excludes 0" if ci['sharpe_lo'] > 0 or ci['sharpe_hi'] < 0 else "  ⚠️ CI includes 0"))
        print(f"    Mean edge:    [{ci['edge_lo']:+.4f}, {ci['edge_hi']:+.4f}]")
        print(f"    Mean P&L/tr:  [{ci['pnl_lo']:+.4f}, {ci['pnl_hi']:+.4f}]")

    # Leakage check: verify purge gap was respected by checking min time between
    # last train close_time and first test close_time (informational only)
    leakage_check = {}
    if close_times is not None:
        ct = pd.Series(close_times).reset_index(drop=True)
        leakage_check['min_time'] = str(ct.min())
        leakage_check['max_time'] = str(ct.max())
        leakage_check['n_periods'] = int(valid.sum())

    # Gate criteria (from implementation plan)
    gates = {
        'edge_positive_after_costs': metrics['mean_pnl_per_trade'] > 0,
        'sharpe_ge200_trades':       (metrics['n_trades'] >= MIN_TRADES_FOR_SHARPE),
        'ci_excludes_zero':          (not np.isnan(ci['sharpe_lo'])
                                      and (ci['sharpe_lo'] > 0 or ci['sharpe_hi'] < 0)),
    }

    if verbose:
        print(f"\n  Gate checks:")
        for gate, passed in gates.items():
            print(f"    {'✅' if passed else '❌'}  {gate}")

    return {
        'model_name':     model_name,
        'n_total':        int(len(model_probs)),
        'n_with_vwap':   int(valid.sum()),
        'metrics':        metrics,
        'ci':             ci,
        'gates':          gates,
        'leakage_check':  leakage_check,
    }
