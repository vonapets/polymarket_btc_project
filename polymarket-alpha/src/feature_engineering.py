#!/usr/bin/env python3
"""Phase 2: Feature Engineering Pipeline

Builds 3-tier features from DuckDB data:
  PRIMARY:       Volatility structure (HAR-RV, GARCH std residuals, Y-Z, G-K)
  SECONDARY:     Mean-reversion (RSI, Bollinger %B, return z-scores, autocorr)
  TERTIARY:      Seasonality (hour/day cyclical encoding)
  SUPPLEMENTARY: Order flow — top 3 only (taker_buy_ratio_15m, funding_rate_zscore)

⚠️  Phase 2.5 Empirical Pivot (see METHODOLOGY_CHANGELOG.md Entry 2):
    EDA ablation study disproved the Phase 0.6 order flow hypothesis.
    Removing ALL order flow features improved accuracy: 57.7% → 58.1%.
    GARCH standardized residuals alone achieve 55.9% — single best feature.
    This file (feature_engineering.py) produces Phase 2 features for EDA reference.
    For the current production feature set, see phase25_analysis.py → feature_engineering_v2().

Outputs a feature matrix aligned to Polymarket market resolution windows.
"""

import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
OUTPUT_DIR = WORKSPACE / "polymarket-alpha" / "data" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load all source data from DuckDB."""
    print("Loading data from DuckDB...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    # BTC perpetual futures 1m klines (PRIMARY data source)
    perp = con.execute("""
        SELECT 
            datetime as ts,
            open, high, low, close, volume,
            quote_volume, trades, taker_buy_base, taker_buy_quote,
            taker_sell_base, taker_buy_ratio
        FROM btc_perp_1m
        ORDER BY timestamp
    """).fetchdf()
    print(f"  btc_perp_1m: {len(perp):,} rows ({perp['ts'].min()} to {perp['ts'].max()})")
    
    # BTC spot 1m klines
    spot = con.execute("""
        SELECT 
            EPOCH_MS(timestamp) as ts,
            open as spot_open, high as spot_high, 
            low as spot_low, close as spot_close, 
            volume as spot_volume
        FROM btc_ohlcv_1m
        ORDER BY timestamp
    """).fetchdf()
    print(f"  btc_ohlcv_1m: {len(spot):,} rows ({spot['ts'].min()} to {spot['ts'].max()})")
    
    # Funding rate
    funding = con.execute("""
        SELECT 
            EPOCH_MS(timestamp) as ts,
            funding_rate
        FROM btc_funding_rate
        ORDER BY timestamp
    """).fetchdf()
    print(f"  btc_funding_rate: {len(funding):,} rows")
    
    # Crypto markets with timing info
    markets = con.execute("""
        SELECT 
            market_id, question, coin, closedTime, createdAt,
            volume, inferred_timeframe
        FROM crypto_15m_markets
        WHERE closedTime IS NOT NULL
        ORDER BY closedTime
    """).fetchdf()
    print(f"  crypto_15m_markets: {len(markets):,} rows")
    
    # Cross-asset
    cross = con.execute("""
        SELECT * FROM cross_asset_daily
    """).fetchdf()
    print(f"  cross_asset_daily: {len(cross):,} rows")
    
    con.close()
    return perp, spot, funding, markets, cross


def compute_primary_features(perp, spot, funding):
    """PRIMARY: Exchange order flow features (THIS IS OUR EDGE).
    
    Uses perpetual futures data which has taker buy/sell volume — 
    a direct proxy for order flow imbalance.
    """
    print("\nComputing PRIMARY features (exchange order flow)...")
    df = perp.copy()
    df = df.set_index('ts').sort_index()
    
    # 1. Taker Buy Ratio (direct from perp klines)
    # Already computed in DuckDB, but let's ensure it's clean
    df['taker_buy_ratio'] = df['taker_buy_base'] / df['volume'].replace(0, np.nan)
    df['taker_sell_base'] = df['volume'] - df['taker_buy_base']
    
    # Taker imbalance: (buy - sell) / total
    df['taker_imbalance'] = (df['taker_buy_base'] - df['taker_sell_base']) / df['volume'].replace(0, np.nan)
    
    # Rolling taker imbalance (smoothed signal)
    for window in [5, 15, 60]:
        df[f'taker_imbalance_{window}m'] = df['taker_imbalance'].rolling(window, min_periods=1).mean()
        df[f'taker_buy_ratio_{window}m'] = df['taker_buy_ratio'].rolling(window, min_periods=1).mean()
    
    # 2. Volume surge detection (unusual activity)
    df['volume_ma_60'] = df['volume'].rolling(60, min_periods=1).mean()
    df['volume_surge'] = df['volume'] / df['volume_ma_60'].replace(0, np.nan)
    df['quote_volume_surge'] = df['quote_volume'] / df['quote_volume'].rolling(60, min_periods=1).mean().replace(0, np.nan)
    
    # 3. Trade intensity (trades per minute relative to normal)
    df['trade_intensity'] = df['trades'] / df['trades'].rolling(60, min_periods=1).mean().replace(0, np.nan)
    
    # 4. Cross-venue basis spread (perp vs spot)
    # Merge spot data
    spot_df = spot.set_index('ts').sort_index()
    df['spot_close'] = spot_df['spot_close'].reindex(df.index, method='ffill')
    df['basis_spread'] = (df['close'] - df['spot_close']) / df['spot_close'].replace(0, np.nan)
    df['basis_spread_5m'] = df['basis_spread'].rolling(5, min_periods=1).mean()
    df['basis_spread_15m'] = df['basis_spread'].rolling(15, min_periods=1).mean()
    
    # 5. Funding rate features (interpolated from 8-hourly to 1-min)
    funding_s = funding.set_index('ts').sort_index()
    funding_s = funding_s[~funding_s.index.duplicated(keep='first')]
    df['funding_rate'] = funding_s['funding_rate'].reindex(df.index, method='ffill')
    
    # Funding rate z-score (deviation from 30-period rolling mean)
    # Since funding is 8-hourly, 30 periods ≈ 10 days
    fr_unique = funding_s['funding_rate'].dropna()
    fr_mean = fr_unique.rolling(30, min_periods=5).mean()
    fr_std = fr_unique.rolling(30, min_periods=5).std()
    fr_zscore = (fr_unique - fr_mean) / fr_std.replace(0, np.nan)
    df['funding_rate_zscore'] = fr_zscore.reindex(df.index, method='ffill')
    
    # 6. Returns and momentum
    df['return_1m'] = df['close'].pct_change()
    df['return_5m'] = df['close'].pct_change(5)
    df['return_15m'] = df['close'].pct_change(15)
    df['return_1h'] = df['close'].pct_change(60)
    
    # Cumulative signed volume (order flow proxy)
    df['signed_volume'] = df['volume'] * np.sign(df['return_1m'].fillna(0))
    df['cum_signed_vol_15m'] = df['signed_volume'].rolling(15, min_periods=1).sum()
    df['cum_signed_vol_1h'] = df['signed_volume'].rolling(60, min_periods=1).sum()
    
    primary_cols = [c for c in df.columns if c.startswith(('taker_', 'volume_', 'quote_volume_',
                    'trade_', 'basis_', 'funding_', 'return_', 'signed_', 'cum_signed_'))]
    print(f"  Generated {len(primary_cols)} primary features")
    
    return df


def compute_secondary_features(df):
    """SECONDARY: Volatility structure features.
    
    HAR-RV at multiple horizons, GARCH conditional variance,
    Yang-Zhang and Garman-Klass estimators.
    """
    print("\nComputing SECONDARY features (volatility structure)...")
    
    # 1. Realized Volatility at multiple horizons (HAR-RV components)
    returns = df['return_1m'].fillna(0)
    
    for window in [5, 15, 30, 60, 240]:
        label = {5: '5m', 15: '15m', 30: '30m', 60: '1h', 240: '4h'}[window]
        df[f'rv_{label}'] = returns.rolling(window, min_periods=max(1, window//2)).std() * np.sqrt(window)
    
    # RV ratio (short-term vs long-term — volatility regime indicator)
    df['rv_ratio_5m_1h'] = df['rv_5m'] / df['rv_1h'].replace(0, np.nan)
    df['rv_ratio_15m_4h'] = df['rv_15m'] / df['rv_4h'].replace(0, np.nan)
    
    # 2. Garman-Klass volatility estimator (uses OHLC — more efficient than close-close)
    log_hl = np.log(df['high'] / df['low'].replace(0, np.nan)) ** 2
    log_co = np.log(df['close'] / df['open'].replace(0, np.nan)) ** 2
    
    for window in [15, 60, 240]:
        label = {15: '15m', 60: '1h', 240: '4h'}[window]
        df[f'gk_vol_{label}'] = np.sqrt(
            0.5 * log_hl.rolling(window, min_periods=window//2).mean() -
            (2 * np.log(2) - 1) * log_co.rolling(window, min_periods=window//2).mean()
        )
    
    # 3. Yang-Zhang volatility (most efficient estimator for OHLC)
    log_oc = np.log(df['open'] / df['close'].shift(1).replace(0, np.nan))
    log_co_yz = np.log(df['close'] / df['open'].replace(0, np.nan))
    log_ho = np.log(df['high'] / df['open'].replace(0, np.nan))
    log_lo = np.log(df['low'] / df['open'].replace(0, np.nan))
    
    for window in [60, 240]:
        label = {60: '1h', 240: '4h'}[window]
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        
        overnight_var = log_oc.rolling(window, min_periods=window//2).var()
        open_close_var = log_co_yz.rolling(window, min_periods=window//2).var()
        rs_var = (log_ho * (log_ho - log_co_yz) + log_lo * (log_lo - log_co_yz)).rolling(window, min_periods=window//2).mean()
        
        df[f'yz_vol_{label}'] = np.sqrt(overnight_var + k * open_close_var + (1 - k) * rs_var)
    
    # 4. Volatility of volatility (vol-of-vol)
    df['vol_of_vol'] = df['rv_15m'].rolling(60, min_periods=15).std()
    
    # 5. GARCH conditional variance as feature
    # Pre-compute on 4H returns for stability, then forward-fill
    try:
        from arch import arch_model
        
        # Use 4-hour returns for stable GARCH fitting
        returns_4h = returns.resample('4h').sum().dropna()
        if len(returns_4h) > 100:
            garch = arch_model(returns_4h * 100, vol='Garch', p=1, q=1, dist='t', rescale=False)
            garch_fit = garch.fit(disp='off', show_warning=False)
            
            garch_cv = garch_fit.conditional_volatility
            garch_resid = garch_fit.resid / garch_cv.replace(0, np.nan)
            
            # Forward-fill to 1-min resolution
            df['garch_cond_vol'] = garch_cv.reindex(df.index, method='ffill')
            df['garch_std_resid'] = garch_resid.reindex(df.index, method='ffill')
            print(f"  GARCH fitted on {len(returns_4h)} 4H returns")
        else:
            df['garch_cond_vol'] = np.nan
            df['garch_std_resid'] = np.nan
            print(f"  GARCH skipped (insufficient data: {len(returns_4h)} 4H returns)")
    except Exception as e:
        df['garch_cond_vol'] = np.nan
        df['garch_std_resid'] = np.nan
        print(f"  GARCH failed: {e}")
    
    secondary_cols = [c for c in df.columns if c.startswith(('rv_', 'gk_', 'yz_', 'vol_of_', 'garch_'))]
    print(f"  Generated {len(secondary_cols)} secondary features")
    
    return df


def compute_tertiary_features(df):
    """TERTIARY: Price patterns (supplementary only — insufficient alone)."""
    print("\nComputing TERTIARY features (price patterns)...")
    
    # 1. Moving average crossovers
    for fast, slow in [(5, 20), (10, 50), (20, 100)]:
        ma_fast = df['close'].rolling(fast, min_periods=1).mean()
        ma_slow = df['close'].rolling(slow, min_periods=1).mean()
        df[f'ma_cross_{fast}_{slow}'] = (ma_fast - ma_slow) / ma_slow.replace(0, np.nan)
    
    # 2. RSI (Relative Strength Index)
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    for window in [14, 28]:
        avg_gain = gain.rolling(window, min_periods=1).mean()
        avg_loss = loss.rolling(window, min_periods=1).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df[f'rsi_{window}'] = 100 - (100 / (1 + rs))
    
    # 3. Bollinger Band width (volatility squeeze detection)
    for window in [20, 60]:
        ma = df['close'].rolling(window, min_periods=1).mean()
        std = df['close'].rolling(window, min_periods=1).std()
        df[f'bb_width_{window}'] = (2 * std) / ma.replace(0, np.nan)
        df[f'bb_position_{window}'] = (df['close'] - ma) / std.replace(0, np.nan)
    
    # 4. Price acceleration
    df['price_accel'] = df['return_1m'].diff()
    df['price_accel_5m'] = df['return_5m'].diff(5)
    
    # 5. High-low range (intrabar volatility proxy)
    df['hl_range'] = (df['high'] - df['low']) / df['close'].replace(0, np.nan)
    df['hl_range_15m'] = df['hl_range'].rolling(15, min_periods=1).mean()
    
    tertiary_cols = [c for c in df.columns if c.startswith(('ma_cross_', 'rsi_', 'bb_', 'price_accel', 'hl_range'))]
    print(f"  Generated {len(tertiary_cols)} tertiary features")
    
    return df


def compute_market_targets(df, markets):
    """Create target variables aligned to Polymarket market windows.
    
    For each crypto Up/Down market, compute:
    - Direction (Up=1, Down=0) based on BTC price movement
    - Return magnitude during the market window
    """
    print("\nComputing market-aligned targets...")
    
    markets = markets.copy()
    
    # Parse market close times
    markets['close_dt'] = pd.to_datetime(markets['closedTime'], utc=True, errors='coerce')
    markets = markets.dropna(subset=['close_dt'])
    markets = markets.sort_values('close_dt')
    
    # For BTC markets, align to BTC price
    btc_markets = markets[markets['coin'] == 'BTC'].copy()
    
    # For each market, get the BTC price at close and some lookback
    results = []
    
    # Convert df index to UTC for alignment
    df_utc = df.copy()
    if df_utc.index.tz is None:
        df_utc.index = df_utc.index.tz_localize('UTC')
    
    for _, market in btc_markets.iterrows():
        close_time = market['close_dt']
        
        # Find the feature row closest to market close
        # Look back 15 minutes for feature snapshot
        feature_time = close_time - pd.Timedelta(minutes=15)
        
        # Find nearest index
        try:
            idx = df_utc.index.get_indexer([feature_time], method='nearest')[0]
            if idx < 0 or idx >= len(df_utc):
                continue
            
            close_idx = df_utc.index.get_indexer([close_time], method='nearest')[0]
            if close_idx < 0 or close_idx >= len(df_utc):
                continue
            
            # Feature snapshot (15 min before market close)
            feature_row = df_utc.iloc[idx]
            
            # Target: price direction during the market window
            price_at_feature = df_utc.iloc[idx]['close']
            price_at_close = df_utc.iloc[close_idx]['close']
            
            if price_at_feature > 0:
                market_return = (price_at_close - price_at_feature) / price_at_feature
                direction = 1 if market_return > 0 else 0
            else:
                continue
            
            result = {
                'market_id': market['market_id'],
                'close_time': close_time,
                'feature_time': feature_time,
                'target_direction': direction,
                'target_return': market_return,
                'btc_price_start': price_at_feature,
                'btc_price_end': price_at_close,
            }
            
            # Add all features from the snapshot
            for col in df_utc.columns:
                if col not in ['open', 'high', 'low', 'close', 'volume', 'quote_volume',
                              'trades', 'taker_buy_base', 'taker_buy_quote',
                              'taker_sell_base', 'spot_close']:
                    result[f'feat_{col}'] = feature_row[col]
            
            results.append(result)
            
        except Exception:
            continue
    
    if results:
        target_df = pd.DataFrame(results)
        print(f"  Created {len(target_df):,} market-aligned samples")
        print(f"  Date range: {target_df['close_time'].min()} to {target_df['close_time'].max()}")
        print(f"  Direction balance: Up={target_df['target_direction'].sum():,} ({target_df['target_direction'].mean():.1%}), "
              f"Down={len(target_df) - target_df['target_direction'].sum():,}")
        print(f"  Mean return: {target_df['target_return'].mean():.4%}")
        return target_df
    
    return pd.DataFrame()


def save_features(df, target_df):
    """Save feature matrix and target-aligned dataset."""
    print("\nSaving features...")
    
    # Save raw 1-min feature matrix (sampled to 5-min to save space)
    df_5m = df.resample('5min').last().dropna(how='all')
    path_5m = OUTPUT_DIR / "btc_features_5m.parquet"
    df_5m.to_parquet(path_5m)
    print(f"  ✅ 5-min features: {path_5m.name} ({len(df_5m):,} rows, {path_5m.stat().st_size/(1024*1024):.1f} MB)")
    
    # Save market-aligned target dataset
    if len(target_df) > 0:
        path_targets = OUTPUT_DIR / "market_targets.parquet"
        target_df.to_parquet(path_targets, index=False)
        print(f"  ✅ Market targets: {path_targets.name} ({len(target_df):,} rows)")
    
    # Also load into DuckDB
    con = duckdb.connect(str(DB_PATH))
    con.execute(f"""
        CREATE OR REPLACE TABLE btc_features_5m AS
        SELECT * FROM read_parquet('{path_5m}')
    """)
    feat_count = con.execute("SELECT COUNT(*) FROM btc_features_5m").fetchone()[0]
    
    if len(target_df) > 0:
        con.execute(f"""
            CREATE OR REPLACE TABLE market_targets AS
            SELECT * FROM read_parquet('{OUTPUT_DIR / "market_targets.parquet"}')
        """)
        target_count = con.execute("SELECT COUNT(*) FROM market_targets").fetchone()[0]
        print(f"  ✅ DuckDB: btc_features_5m ({feat_count:,}), market_targets ({target_count:,})")
    
    con.close()


def print_feature_summary(df):
    """Print feature statistics."""
    print("\n" + "="*60)
    print("FEATURE SUMMARY")
    print("="*60)
    
    # Categorize features
    categories = {
        'PRIMARY (Order Flow)': [c for c in df.columns if c.startswith(('taker_', 'volume_', 'quote_volume_',
                                  'trade_', 'basis_', 'funding_', 'signed_', 'cum_signed_'))],
        'SECONDARY (Volatility)': [c for c in df.columns if c.startswith(('rv_', 'gk_', 'yz_', 'vol_of_', 'garch_'))],
        'TERTIARY (Price)': [c for c in df.columns if c.startswith(('return_', 'ma_cross_', 'rsi_', 'bb_', 'price_accel', 'hl_range'))],
    }
    
    total = 0
    for cat_name, cols in categories.items():
        print(f"\n  {cat_name}: {len(cols)} features")
        for c in sorted(cols):
            series = df[c].dropna()
            if len(series) > 0:
                print(f"    {c:<30} mean={series.mean():>10.6f}  std={series.std():>10.6f}  "
                      f"null%={df[c].isna().mean()*100:.1f}%")
            total += 1
    
    print(f"\n  TOTAL FEATURES: {total}")


def main():
    print("="*60)
    print("PHASE 2: FEATURE ENGINEERING")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*60)
    
    # Load data
    perp, spot, funding, markets, cross = load_data()
    
    # Compute features (3 tiers)
    df = compute_primary_features(perp, spot, funding)
    df = compute_secondary_features(df)
    df = compute_tertiary_features(df)
    
    # Summary
    print_feature_summary(df)
    
    # Create market-aligned targets
    target_df = compute_market_targets(df, markets)
    
    # Save
    save_features(df, target_df)
    
    print(f"\n{'='*60}")
    print("FEATURE ENGINEERING COMPLETE ✅")
    print(f"{'='*60}")
    
    return df, target_df


if __name__ == '__main__':
    df, target_df = main()
