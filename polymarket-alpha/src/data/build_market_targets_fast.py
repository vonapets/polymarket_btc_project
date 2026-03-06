#!/usr/bin/env python3
"""build_market_targets_fast.py — Memory-efficient target alignment using pandas merge_asof

Previous version OOM'd with DuckDB LATERAL JOINs on 26K+ markets × 519K prices.
This version loads the price index once into pandas and uses merge_asof for O(n log n) alignment.
"""
import duckdb, pandas as pd, numpy as np, re
from pathlib import Path

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH   = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
FEAT_DIR  = WORKSPACE / "polymarket-alpha" / "data" / "features"


def parse_strike(question):
    m = re.search(r'\$(\d[\d,]*\.?\d*)\s*([kKmM]?)', question)
    if not m: return None
    num = float(m.group(1).replace(',', ''))
    mult = {'k':1000,'K':1000,'m':1e6,'M':1e6}.get(m.group(2), 1)
    return num * mult


def parse_range(question):
    m = re.search(r'\$(\d[\d,kKmM\.]+)\s*(?:and|to|-)\s*\$(\d[\d,kKmM\.]+)', question, re.I)
    if not m: return None, None
    def p(s):
        s = s.replace(',','')
        mult = {'k':1000,'K':1000,'m':1e6,'M':1e6}.get(s[-1] if s[-1].isalpha() else '', 1)
        try: return float(re.sub(r'[kKmM]$','',s)) * mult
        except: return None
    lo, hi = p(m.group(1)), p(m.group(2))
    return (min(lo,hi), max(lo,hi)) if lo and hi else (None, None)


def load_price_index(con):
    """Load unified price series into pandas — sorted by timestamp for merge_asof."""
    print("  Loading price index...")
    
    # Get 1-min data
    prices_1m = con.execute("""
        SELECT epoch_ms(timestamp) AS ts, open, high, low, close
        FROM btc_ohlcv_1m
    """).fetchdf()
    
    # Get daily data for dates before 1m coverage
    min_1m_ts = prices_1m['ts'].min()
    prices_daily = con.execute("""
        SELECT CAST(date AS TIMESTAMP WITH TIME ZONE) AS ts, open, high, low, close
        FROM btc_ohlcv_daily
        WHERE CAST(date AS TIMESTAMP WITH TIME ZONE) < ?
    """, [min_1m_ts]).fetchdf()
    
    prices = pd.concat([prices_1m, prices_daily], ignore_index=True)
    prices['ts'] = pd.to_datetime(prices['ts'], utc=True)
    prices = prices.sort_values('ts').reset_index(drop=True)
    print(f"  Price index: {len(prices):,} rows ({prices['ts'].min()} to {prices['ts'].max()})")
    return prices


def lookup_price(prices, ts):
    """Get the closest price at or before timestamp ts using searchsorted."""
    idx = prices['ts'].searchsorted(ts, side='right') - 1
    if idx < 0:
        return None
    return prices.iloc[idx]['close']


def batch_lookup_prices(prices, timestamps):
    """Vectorized price lookup for a Series of timestamps using merge_asof."""
    ts_df = pd.DataFrame({'ts': pd.to_datetime(timestamps, utc=True)}).sort_values('ts')
    ts_df['_orig_idx'] = ts_df.index
    
    merged = pd.merge_asof(
        ts_df, prices[['ts', 'close']],
        on='ts', direction='backward'
    )
    # Restore original order
    merged = merged.set_index('_orig_idx').sort_index()
    return merged['close'].values


def main():
    print("="*70)
    print("BUILDING MARKET TARGET DATASETS (memory-efficient)")
    print("="*70)

    con = duckdb.connect(str(DB_PATH), read_only=True)
    prices = load_price_index(con)

    # ── DAILY DIRECTION ───────────────────────────────────────────────────────
    print("\n=== DAILY DIRECTION ===")
    markets_dd = con.execute("""
        SELECT market_id, question, CAST(closedTime AS TIMESTAMPTZ) AS closedTime, volume
        FROM crypto_15m_markets
        WHERE coin = 'BTC'
        AND (timeframe ILIKE '%daily%' OR inferred_timeframe = 'daily')
        AND closedTime IS NOT NULL
        ORDER BY closedTime
    """).fetchdf()
    print(f"  Markets found: {len(markets_dd):,}")

    if len(markets_dd) > 0:
        markets_dd['closedTime'] = pd.to_datetime(markets_dd['closedTime'], utc=True)
        markets_dd['open_ts'] = markets_dd['closedTime'] - pd.Timedelta(hours=24)
        
        markets_dd['settle_price'] = batch_lookup_prices(prices, markets_dd['closedTime'])
        markets_dd['open_price'] = batch_lookup_prices(prices, markets_dd['open_ts'])
        
        dd = markets_dd.dropna(subset=['settle_price', 'open_price']).copy()
        dd = dd[dd['open_price'] > 0].copy()
        dd['target_direction'] = (dd['settle_price'] > dd['open_price']).astype(int)
        dd['target_return'] = (dd['settle_price'] - dd['open_price']) / dd['open_price']
        dd = dd.rename(columns={'closedTime': 'close_time'})
        dd = dd[['market_id', 'question', 'close_time', 'open_price', 'settle_price',
                 'target_direction', 'target_return', 'volume']].reset_index(drop=True)
        print(f"  Aligned: {len(dd):,}  Up rate: {dd['target_direction'].mean():.1%}")
    else:
        dd = pd.DataFrame()

    # ── DAILY LEVEL ───────────────────────────────────────────────────────────
    print("\n=== DAILY LEVEL ===")
    raw_dl = con.execute("""
        SELECT question, volume, CAST(closedTime AS TIMESTAMPTZ) AS closedTime
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND (question ILIKE '%above%')
        AND (question ILIKE '%on %' OR question ILIKE '%at noon%')
        AND closedTime IS NOT NULL AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    print(f"  Markets found: {len(raw_dl):,}")

    if len(raw_dl) > 0:
        raw_dl['strike'] = raw_dl['question'].apply(parse_strike)
        raw_dl = raw_dl.dropna(subset=['strike'])
        raw_dl['closedTime'] = pd.to_datetime(raw_dl['closedTime'], utc=True)
        raw_dl['open_ts'] = raw_dl['closedTime'] - pd.Timedelta(hours=24)
        
        raw_dl['settle_price'] = batch_lookup_prices(prices, raw_dl['closedTime'])
        raw_dl['open_price'] = batch_lookup_prices(prices, raw_dl['open_ts'])
        
        dl = raw_dl.dropna(subset=['settle_price', 'open_price']).copy()
        dl['target_above'] = (dl['settle_price'] > dl['strike']).astype(int)
        dl['moneyness_at_open'] = np.log(dl['open_price'] / dl['strike'])
        dl['moneyness_at_settle'] = np.log(dl['settle_price'] / dl['strike'])
        dl = dl.rename(columns={'closedTime': 'close_time'})
        dl = dl[['question', 'close_time', 'strike', 'open_price', 'settle_price',
                 'volume', 'target_above', 'moneyness_at_open', 'moneyness_at_settle']].reset_index(drop=True)
        print(f"  Aligned: {len(dl):,}  Above-strike: {dl['target_above'].mean():.1%}")
    else:
        dl = pd.DataFrame()

    # ── RANGE ─────────────────────────────────────────────────────────────────
    print("\n=== RANGE ===")
    raw_rng = con.execute("""
        SELECT question, volume, CAST(closedTime AS TIMESTAMPTZ) AS closedTime
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND question ILIKE '%between%'
        AND closedTime IS NOT NULL AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    print(f"  Markets found: {len(raw_rng):,}")

    if len(raw_rng) > 0:
        bounds = raw_rng['question'].apply(lambda q: pd.Series(parse_range(q), index=['lo','hi']))
        raw_rng = pd.concat([raw_rng, bounds], axis=1).dropna(subset=['lo','hi'])
        raw_rng['closedTime'] = pd.to_datetime(raw_rng['closedTime'], utc=True)
        raw_rng['open_ts'] = raw_rng['closedTime'] - pd.Timedelta(hours=24)
        
        raw_rng['settle_price'] = batch_lookup_prices(prices, raw_rng['closedTime'])
        raw_rng['open_price'] = batch_lookup_prices(prices, raw_rng['open_ts'])
        
        rng = raw_rng.dropna(subset=['settle_price', 'open_price']).copy()
        rng['target_in_range'] = ((rng['settle_price'] >= rng['lo']) & 
                                   (rng['settle_price'] <= rng['hi'])).astype(int)
        rng['range_width_pct'] = (rng['hi'] - rng['lo']) / rng['open_price']
        rng['center_moneyness'] = np.log(((rng['lo']+rng['hi'])/2) / rng['open_price'])
        rng['lower_moneyness'] = np.log(rng['lo'] / rng['open_price'])
        rng['upper_moneyness'] = np.log(rng['hi'] / rng['open_price'])
        rng = rng.rename(columns={'closedTime': 'close_time', 'lo': 'lower_bound', 'hi': 'upper_bound'})
        rng = rng[['question', 'close_time', 'lower_bound', 'upper_bound', 'open_price',
                   'settle_price', 'volume', 'target_in_range', 'range_width_pct',
                   'center_moneyness', 'lower_moneyness', 'upper_moneyness']].reset_index(drop=True)
        print(f"  Aligned: {len(rng):,}  In-range: {rng['target_in_range'].mean():.1%}")
    else:
        rng = pd.DataFrame()

    # ── MONTHLY TARGET ────────────────────────────────────────────────────────
    print("\n=== MONTHLY TARGET ===")
    raw_mo = con.execute("""
        SELECT question, volume,
               CAST(closedTime AS TIMESTAMPTZ) AS closedTime,
               CAST(createdAt  AS TIMESTAMPTZ) AS createdAt
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND (question ILIKE '%reach%' OR question ILIKE '%hit%')
        AND closedTime IS NOT NULL AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    print(f"  Markets found: {len(raw_mo):,}")

    if len(raw_mo) > 0:
        raw_mo['strike'] = raw_mo['question'].apply(parse_strike)
        raw_mo = raw_mo.dropna(subset=['strike'])
        raw_mo['closedTime'] = pd.to_datetime(raw_mo['closedTime'], utc=True)
        raw_mo['createdAt'] = pd.to_datetime(raw_mo['createdAt'], utc=True)
        raw_mo['dte'] = (raw_mo['closedTime'] - raw_mo['createdAt']).dt.days
        raw_mo = raw_mo[(raw_mo['dte'] > 0) & (raw_mo['dte'] <= 400)].copy()

        # Get spot at creation
        raw_mo['spot_at_creation'] = batch_lookup_prices(prices, raw_mo['createdAt'])
        raw_mo = raw_mo.dropna(subset=['spot_at_creation']).copy()
        raw_mo['direction'] = np.where(raw_mo['strike'] > raw_mo['spot_at_creation'], 'up', 'down')
        raw_mo['moneyness'] = np.log(raw_mo['spot_at_creation'] / raw_mo['strike'])

        # For path-dependent check, scan max/min prices in the window
        # Do this in batches to avoid memory issues
        print("  Computing path-dependent touch outcomes...")
        touched = []
        for i, row in raw_mo.iterrows():
            mask = (prices['ts'] >= row['createdAt']) & (prices['ts'] <= row['closedTime'])
            window = prices.loc[mask]
            if len(window) == 0:
                touched.append(np.nan)
                continue
            if row['direction'] == 'up':
                touched.append(1 if window['high'].max() >= row['strike'] else 0)
            else:
                touched.append(1 if window['low'].min() <= row['strike'] else 0)
        
        raw_mo['target_touched'] = touched
        mo = raw_mo.dropna(subset=['target_touched']).copy()
        mo['target_touched'] = mo['target_touched'].astype(int)
        mo = mo.rename(columns={'closedTime': 'close_time', 'createdAt': 'created_at'})
        mo = mo[['question', 'close_time', 'created_at', 'strike', 'spot_at_creation',
                 'dte', 'volume', 'moneyness', 'direction', 'target_touched']].reset_index(drop=True)
        print(f"  Aligned: {len(mo):,}  Touch rate: {mo['target_touched'].mean():.1%}  "
              f"DTE range: {mo['dte'].min()}-{mo['dte'].max()} days")
    else:
        mo = pd.DataFrame()

    con.close()

    # Save all target files
    FEAT_DIR.mkdir(exist_ok=True)
    if len(dd)  > 0: dd.to_parquet(FEAT_DIR / "targets_daily_direction.parquet",  index=False)
    if len(dl)  > 0: dl.to_parquet(FEAT_DIR / "targets_daily_level.parquet",      index=False)
    if len(rng) > 0: rng.to_parquet(FEAT_DIR / "targets_range.parquet",           index=False)
    if len(mo)  > 0: mo.to_parquet(FEAT_DIR / "targets_monthly.parquet",          index=False)

    print(f"\n{'='*70}")
    print(f"TARGET DATASETS SAVED to {FEAT_DIR}")
    print(f"  targets_daily_direction : {len(dd):,}")
    print(f"  targets_daily_level     : {len(dl):,}")
    print(f"  targets_range           : {len(rng):,}")
    print(f"  targets_monthly         : {len(mo):,}")
    print(f"{'='*70}")
    return dd, dl, rng, mo


if __name__ == '__main__':
    main()
