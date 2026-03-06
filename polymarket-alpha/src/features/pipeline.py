#!/usr/bin/env python3
"""src/features/pipeline.py — Production Feature Pipeline (Phase 2.5 v2)

Feature priority after empirical pivot (Phase 2.5):
  PRIMARY:       Volatility structure (GARCH std residuals, HAR-RV, Y-Z, G-K)
  SECONDARY:     Mean-reversion (multi-TF RSI, BB %B, Keltner, return z-scores, autocorr)
  TERTIARY:      Seasonality (hour/day cyclical encoding)
  SUPPLEMENTARY: Order flow — top 3 only (taker_buy_ratio_15m, funding_rate_zscore)

Evidence: GARCH standardized residuals alone = 55.9% accuracy.
Mean-reversion signal strongest in low-vol regimes (corr -0.071 vs -0.018).
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEATURES_DIR = WORKSPACE / "polymarket-alpha" / "data" / "features"

# ── Canonical feature groups (post Phase 2.5) ────────────────────────────────
VOLATILITY_FEATURES = [
    'garch_std_resid',            # SINGLE BEST: 55.9% alone
    'garch_cond_vol',
    'rv_5m', 'rv_15m', 'rv_30m', 'rv_1h', 'rv_4h',
    'rv_ratio_5m_1h', 'rv_ratio_15m_4h',
    'gk_vol_15m', 'gk_vol_1h', 'gk_vol_4h',
    'yz_vol_1h', 'yz_vol_4h',
    'vol_of_vol', 'rv_1h_pctile',
]

MEAN_REVERSION_FEATURES = [
    'rsi_5', 'rsi_14', 'rsi_28', 'rsi_56',
    'rsi_14_dev', 'rsi_14_dev_sq',
    'bb_pctb_20', 'bb_pctb_60',
    'keltner_pos_20',
    'return_autocorr_30', 'return_autocorr_60', 'return_autocorr_240',
    'return_zscore_15', 'return_zscore_60', 'return_zscore_240',
]

SEASONALITY_FEATURES = [
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
]

ORDER_FLOW_SUPPLEMENTARY = [
    'taker_buy_ratio_15m',
    'taker_imbalance_15m',
    'funding_rate_zscore',
]

RETURNS_FEATURES = [
    'return_1m', 'return_5m', 'return_15m', 'return_1h',
    'hl_range_15m',
]

ALL_FEATURES = (
    VOLATILITY_FEATURES + MEAN_REVERSION_FEATURES
    + SEASONALITY_FEATURES + ORDER_FLOW_SUPPLEMENTARY
    + RETURNS_FEATURES
)

# Best subset from ablation (MR + Volatility, 30 features, 57.8% LR baseline)
BEST_SUBSET = [f for f in VOLATILITY_FEATURES + MEAN_REVERSION_FEATURES
               if f not in ('rv_1h_pctile',)]


def _compute_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=1).mean()
    loss = (-delta).clip(lower=0).rolling(window, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(perp: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Build the full v2 feature matrix from raw 1-min perpetual futures data.

    Args:
        perp: DataFrame indexed by datetime with OHLCV + taker cols
        funding: DataFrame with columns [ts, funding_rate]

    Returns:
        Feature DataFrame indexed by datetime, all v2 features
    """
    df = pd.DataFrame(index=perp.index)
    close = perp['close']
    returns = close.pct_change()

    # ── PRIMARY: Volatility Structure ────────────────────────────────────────

    # HAR-RV at multiple horizons
    for w, lbl in [(5,'5m'),(15,'15m'),(30,'30m'),(60,'1h'),(240,'4h')]:
        df[f'rv_{lbl}'] = returns.rolling(w, min_periods=max(1, w//2)).std() * np.sqrt(w)

    df['rv_ratio_5m_1h']   = df['rv_5m']  / df['rv_1h'].replace(0, np.nan)
    df['rv_ratio_15m_4h']  = df['rv_15m'] / df['rv_4h'].replace(0, np.nan)
    df['vol_of_vol']       = df['rv_15m'].rolling(60, min_periods=15).std()
    df['rv_1h_pctile']     = df['rv_1h'].rolling(1440, min_periods=60).rank(pct=True)

    # Garman-Klass estimator
    log_hl = np.log(perp['high'] / perp['low'].replace(0, np.nan)) ** 2
    log_co = np.log(close / perp['open'].replace(0, np.nan)) ** 2
    for w, lbl in [(15,'15m'),(60,'1h'),(240,'4h')]:
        df[f'gk_vol_{lbl}'] = np.sqrt(
            0.5  * log_hl.rolling(w, min_periods=w//2).mean()
            - (2*np.log(2)-1) * log_co.rolling(w, min_periods=w//2).mean()
        )

    # Yang-Zhang estimator
    log_oc   = np.log(perp['open'] / close.shift(1).replace(0, np.nan))
    log_co_yz = np.log(close / perp['open'].replace(0, np.nan))
    log_ho   = np.log(perp['high'] / perp['open'].replace(0, np.nan))
    log_lo   = np.log(perp['low']  / perp['open'].replace(0, np.nan))
    for w, lbl in [(60,'1h'),(240,'4h')]:
        k   = 0.34 / (1.34 + (w+1)/(w-1))
        ov  = log_oc.rolling(w, min_periods=w//2).var()
        ocv = log_co_yz.rolling(w, min_periods=w//2).var()
        rsv = (log_ho*(log_ho-log_co_yz) + log_lo*(log_lo-log_co_yz)).rolling(w, min_periods=w//2).mean()
        df[f'yz_vol_{lbl}'] = np.sqrt(ov + k*ocv + (1-k)*rsv)

    # GARCH conditional variance + standardized residuals (fitted on 4H returns)
    try:
        from arch import arch_model
        returns_4h = returns.resample('4h').sum().dropna()
        if len(returns_4h) > 100:
            garch = arch_model(returns_4h * 100, vol='Garch', p=1, q=1,
                               dist='t', rescale=False)
            gfit = garch.fit(disp='off', show_warning=False)
            df['garch_cond_vol']  = gfit.conditional_volatility.reindex(df.index, method='ffill')
            df['garch_std_resid'] = (
                (gfit.resid / gfit.conditional_volatility.replace(0, np.nan))
                .reindex(df.index, method='ffill')
            )
        else:
            df['garch_cond_vol']  = np.nan
            df['garch_std_resid'] = np.nan
    except Exception:
        df['garch_cond_vol']  = np.nan
        df['garch_std_resid'] = np.nan

    # ── SECONDARY: Mean-Reversion ────────────────────────────────────────────

    for w in [5, 14, 28, 56]:
        df[f'rsi_{w}'] = _compute_rsi(close, w)

    df['rsi_14_dev']    = df['rsi_14'] - 50
    df['rsi_14_dev_sq'] = df['rsi_14_dev'] ** 2   # quadratic threshold effect

    # Bollinger %B
    for w in [20, 60]:
        ma  = close.rolling(w, min_periods=1).mean()
        std = close.rolling(w, min_periods=1).std()
        df[f'bb_pctb_{w}'] = (close - (ma - 2*std)) / (4 * std.replace(0, np.nan))

    # Keltner Channel position
    ema = close.ewm(span=20).mean()
    atr = (perp['high'] - perp['low']).rolling(20, min_periods=1).mean()
    df['keltner_pos_20'] = (close - ema) / (1.5 * atr.replace(0, np.nan))

    # Return autocorrelation (negative = mean-reverting regime)
    for w in [30, 60, 240]:
        df[f'return_autocorr_{w}'] = returns.rolling(w, min_periods=10).apply(
            lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 10 else 0, raw=False
        )

    # Z-scored returns
    for w in [15, 60, 240]:
        ret_ma  = returns.rolling(w, min_periods=1).mean()
        ret_std = returns.rolling(w, min_periods=1).std()
        df[f'return_zscore_{w}'] = (returns - ret_ma) / ret_std.replace(0, np.nan)

    # ── TERTIARY: Seasonality ─────────────────────────────────────────────────

    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df.index.dayofweek / 7)

    # ── SUPPLEMENTARY: Order Flow (top 3 only) ────────────────────────────────

    if 'taker_buy_base' in perp.columns and 'volume' in perp.columns:
        tbr = perp['taker_buy_base'] / perp['volume'].replace(0, np.nan)
        df['taker_buy_ratio_15m']   = tbr.rolling(15, min_periods=1).mean()
        tsell = perp['volume'] - perp['taker_buy_base']
        imb = (perp['taker_buy_base'] - tsell) / perp['volume'].replace(0, np.nan)
        df['taker_imbalance_15m']   = imb.rolling(15, min_periods=1).mean()

    if funding is not None and len(funding) > 0:
        fs = funding.set_index('ts').sort_index()
        fs = fs[~fs.index.duplicated(keep='first')]
        df['funding_rate'] = fs['funding_rate'].reindex(df.index, method='ffill')
        fr = fs['funding_rate'].dropna()
        fr_z = (fr - fr.rolling(30, min_periods=5).mean()) / fr.rolling(30, min_periods=5).std().replace(0, np.nan)
        df['funding_rate_zscore'] = fr_z.reindex(df.index, method='ffill')

    # ── RETURNS (input features, not targets) ────────────────────────────────

    df['return_1m']    = returns
    df['return_5m']    = close.pct_change(5)
    df['return_15m']   = close.pct_change(15)
    df['return_1h']    = close.pct_change(60)
    df['hl_range_15m'] = ((perp['high']-perp['low']) / close.replace(0, np.nan)).rolling(15, min_periods=1).mean()

    return df


def load_features(version: str = 'v2') -> pd.DataFrame:
    """Load pre-computed aligned feature dataset."""
    suffix = '_v2' if version == 'v2' else ''
    path = FEATURES_DIR / f"market_targets{suffix}.parquet"
    return pd.read_parquet(path)


def get_feature_cols(df: pd.DataFrame, group: str = 'best') -> list[str]:
    """Return feature column names from an aligned dataset.

    group options: 'all', 'best', 'volatility', 'mean_reversion', 'supplementary'
    """
    prefix = 'feat_'
    available = [c for c in df.columns if c.startswith(prefix)]

    def match(names):
        return [f'{prefix}{n}' for n in names if f'{prefix}{n}' in available]

    if group == 'volatility':
        return match(VOLATILITY_FEATURES)
    if group == 'mean_reversion':
        return match(MEAN_REVERSION_FEATURES)
    if group == 'supplementary':
        return match(ORDER_FLOW_SUPPLEMENTARY)
    if group == 'best':
        return match(BEST_SUBSET)
    return available  # 'all'
