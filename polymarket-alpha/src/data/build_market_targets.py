#!/usr/bin/env python3
"""build_market_targets.py — Align all BTC market types to settlement outcomes

Computes outcome labels for:
  - DAILY_DIRECTION: "BTC Up or Down on [date]?" → 1=Up, 0=Down
  - DAILY_LEVEL: "BTC above $X on [date]?" → 1=above, 0=below
  - RANGE: "BTC between $X-$Y on [date]?" → 1=in range, 0=outside
  - MONTHLY_TARGET: "Will BTC reach $X by [month]?" → 1=yes, 0=no
"""

import duckdb, pandas as pd, numpy as np, re
from pathlib import Path
from datetime import timezone

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH   = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
FEAT_DIR  = WORKSPACE / "polymarket-alpha" / "data" / "features"


def parse_strike(question):
    """Extract dollar strike from question text."""
    # Match $123,000 or $123k or $123K
    m = re.search(r'\$(\d[\d,\.]*[kKmM]?)', question)
    if not m:
        return None
    s = m.group(1).replace(',', '').replace('.', '')
    mult = 1
    if s[-1] in ('k', 'K'): s, mult = s[:-1], 1_000
    elif s[-1] in ('m', 'M'): s, mult = s[:-1], 1_000_000
    try:
        return float(s) * mult
    except:
        return None


def parse_range(question):
    """Extract lower and upper bounds from range question."""
    # "between $80000 and $82000" or "between $80K and $82K"
    m = re.search(r'\$(\d[\d,kKmM\.]+).*?(?:and|to)\s+\$(\d[\d,kKmM\.]+)', question, re.IGNORECASE)
    if not m:
        return None, None
    def parse_num(s):
        s = s.replace(',', '')
        mult = 1
        if s[-1] in ('k','K'): s, mult = s[:-1], 1_000
        elif s[-1] in ('m','M'): s, mult = s[:-1], 1_000_000
        try: return float(s) * mult
        except: return None
    lo = parse_num(m.group(1))
    hi = parse_num(m.group(2))
    return (min(lo, hi), max(lo, hi)) if lo and hi else (None, None)


def get_btc_price_at(con, ts):
    """Get nearest BTC price to a given timestamp from btc_ohlcv_1m."""
    try:
        result = con.execute("""
            SELECT close, datetime FROM btc_ohlcv_1m
            WHERE datetime <= ? 
            ORDER BY datetime DESC LIMIT 1
        """, [ts]).fetchone()
        return result[0] if result else None
    except:
        # Fallback to 4h
        try:
            result = con.execute("""
                SELECT close FROM btc_ohlcv_4h
                WHERE timestamp <= ?
                ORDER BY timestamp DESC LIMIT 1
            """, [ts]).fetchone()
            return result[0] if result else None
        except:
            return None


def build_daily_direction_targets(con):
    """Build targets for 'Bitcoin Up or Down on [date]?' markets."""
    print("\n=== DAILY DIRECTION TARGETS ===")
    
    markets = con.execute("""
        SELECT market_id, question, closedTime, volume, token1, token2
        FROM crypto_15m_markets
        WHERE coin = 'BTC' 
        AND (timeframe ILIKE '%daily%' OR inferred_timeframe = 'daily')
        AND closedTime IS NOT NULL
        ORDER BY closedTime
    """).fetchdf()
    
    print(f"  BTC daily direction markets: {len(markets):,}")
    
    rows = []
    for _, mkt in markets.iterrows():
        close_ts = pd.to_datetime(mkt['closedTime'])
        
        # Price at settlement (close_ts) vs price at market open (~midnight UTC)
        settle_price = get_btc_price_at(con, close_ts)
        
        # Open: 24h before settlement
        open_ts = close_ts - pd.Timedelta(hours=24)
        open_price = get_btc_price_at(con, open_ts)
        
        if settle_price is None or open_price is None or open_price == 0:
            continue
        
        direction = 1 if settle_price > open_price else 0  # 1=Up
        ret = (settle_price - open_price) / open_price
        
        rows.append({
            'market_id': mkt['market_id'],
            'question': mkt['question'],
            'close_time': close_ts,
            'open_price': open_price,
            'settle_price': settle_price,
            'target_direction': direction,  # 1=Up, 0=Down
            'target_return': ret,
            'volume': mkt['volume'],
        })
    
    df = pd.DataFrame(rows)
    print(f"  Aligned: {len(df):,} markets ({len(df)/len(markets):.1%} fill rate)")
    if len(df) > 0:
        print(f"  Up rate: {df['target_direction'].mean():.1%}")
        print(f"  Date range: {df['close_time'].min().date()} to {df['close_time'].max().date()}")
    return df


def build_daily_level_targets(con):
    """Build targets for 'Bitcoin above $X on [date]?' markets."""
    print("\n=== DAILY LEVEL TARGETS ===")
    
    markets = con.execute("""
        SELECT question, volume, closedTime
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND question ILIKE '%above%'
        AND (question ILIKE '%on %' OR question ILIKE '%at noon%' OR question ILIKE '%at 1pm%')
        AND closedTime IS NOT NULL
        AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    
    print(f"  DAILY_LEVEL markets: {len(markets):,}")
    
    rows = []
    for _, mkt in markets.iterrows():
        strike = parse_strike(mkt['question'])
        if strike is None:
            continue
        
        close_ts = pd.to_datetime(mkt['closedTime'])
        settle_price = get_btc_price_at(con, close_ts)
        
        if settle_price is None:
            continue
        
        outcome = 1 if settle_price > strike else 0
        moneyness = np.log(settle_price / strike) if strike > 0 else None
        
        # Days before settlement: estimate time of market creation (assume ~24h before)
        # For features we need the price/vol at market open
        open_ts = close_ts - pd.Timedelta(hours=24)
        open_price = get_btc_price_at(con, open_ts)
        
        if open_price is None or moneyness is None:
            continue
        
        forward_moneyness = np.log(open_price / strike)  # at prediction time
        
        rows.append({
            'question': mkt['question'],
            'close_time': close_ts,
            'strike': strike,
            'open_price': open_price,
            'settle_price': settle_price,
            'moneyness_at_open': forward_moneyness,
            'moneyness_at_settle': moneyness,
            'target_above': outcome,  # 1=above strike, 0=below
            'volume': mkt['volume'],
        })
    
    df = pd.DataFrame(rows)
    print(f"  Aligned: {len(df):,} markets ({len(df)/max(len(markets),1):.1%} fill rate)")
    if len(df) > 0:
        print(f"  Above-strike rate: {df['target_above'].mean():.1%}")
        print(f"  Moneyness range: {df['moneyness_at_open'].min():.3f} to {df['moneyness_at_open'].max():.3f}")
    return df


def build_range_targets(con):
    """Build targets for 'BTC between $X and $Y on [date]?' markets."""
    print("\n=== RANGE TARGETS ===")
    
    markets = con.execute("""
        SELECT question, volume, closedTime
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND (question ILIKE '%between%' OR question ILIKE '%range%')
        AND closedTime IS NOT NULL
        AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    
    print(f"  RANGE markets: {len(markets):,}")
    
    rows = []
    for _, mkt in markets.iterrows():
        lo, hi = parse_range(mkt['question'])
        if lo is None or hi is None:
            continue
        
        close_ts = pd.to_datetime(mkt['closedTime'])
        settle_price = get_btc_price_at(con, close_ts)
        
        if settle_price is None:
            continue
        
        outcome = 1 if lo <= settle_price <= hi else 0
        
        open_ts = close_ts - pd.Timedelta(hours=24)
        open_price = get_btc_price_at(con, open_ts)
        if open_price is None:
            continue
        
        range_width = hi - lo
        lower_mono = np.log(open_price / lo) if lo > 0 else 0
        upper_mono = np.log(open_price / hi) if hi > 0 else 0
        center = (lo + hi) / 2
        center_mono = np.log(open_price / center) if center > 0 else 0
        
        rows.append({
            'question': mkt['question'],
            'close_time': close_ts,
            'lower_bound': lo,
            'upper_bound': hi,
            'open_price': open_price,
            'settle_price': settle_price,
            'range_width': range_width,
            'range_width_pct': range_width / open_price,
            'center_moneyness': center_mono,
            'lower_moneyness': lower_mono,
            'upper_moneyness': upper_mono,
            'target_in_range': outcome,
            'volume': mkt['volume'],
        })
    
    df = pd.DataFrame(rows)
    print(f"  Aligned: {len(df):,} markets ({len(df)/max(len(markets),1):.1%} fill rate)")
    if len(df) > 0:
        print(f"  In-range rate: {df['target_in_range'].mean():.1%}")
        print(f"  Avg range width: {df['range_width_pct'].mean():.1%} of spot")
    return df


def build_monthly_targets(con):
    """Build targets for 'Will BTC reach $X by [month]?' markets."""
    print("\n=== MONTHLY TARGET TARGETS ===")
    
    markets = con.execute("""
        SELECT question, volume, closedTime, createdAt
        FROM markets
        WHERE (question ILIKE '%bitcoin%' OR question ILIKE '%btc%')
        AND (question ILIKE '%reach%' OR question ILIKE '%hit%')
        AND (question ILIKE '%by %' OR question ILIKE '%before%' OR question ILIKE '%in 20%')
        AND closedTime IS NOT NULL
        AND closedTime > '2023-01-01'
        ORDER BY closedTime
    """).fetchdf()
    
    print(f"  MONTHLY_TARGET markets: {len(markets):,}")
    
    rows = []
    for _, mkt in markets.iterrows():
        strike = parse_strike(mkt['question'])
        if strike is None:
            continue
        
        close_ts   = pd.to_datetime(mkt['closedTime'])
        created_ts = pd.to_datetime(mkt['createdAt'])
        
        # At prediction time (created_at), get spot price
        spot = get_btc_price_at(con, created_ts)
        if spot is None:
            continue
        
        # Days to expiry
        dte = (close_ts - created_ts).days
        if dte <= 0 or dte > 400:
            continue
        
        # Did BTC touch the strike at any point? 
        # Check max/min high prices over the period
        direction = 'up' if strike > spot else 'down'
        
        if direction == 'up':
            result = con.execute("""
                SELECT MAX(high) FROM btc_ohlcv_1m
                WHERE datetime BETWEEN ? AND ?
            """, [created_ts, close_ts]).fetchone()
            max_price = result[0] if result else None
            touched = 1 if (max_price and max_price >= strike) else 0
        else:
            result = con.execute("""
                SELECT MIN(low) FROM btc_ohlcv_1m
                WHERE datetime BETWEEN ? AND ?
            """, [created_ts, close_ts]).fetchone()
            min_price = result[0] if result else None
            touched = 1 if (min_price and min_price <= strike) else 0
        
        moneyness = np.log(spot / strike) if strike > 0 else 0
        
        rows.append({
            'question': mkt['question'],
            'close_time': close_ts,
            'created_at': created_ts,
            'strike': strike,
            'spot_at_creation': spot,
            'moneyness': moneyness,
            'dte': dte,
            'direction': direction,
            'target_touched': touched,
            'volume': mkt['volume'],
        })
    
    df = pd.DataFrame(rows)
    print(f"  Aligned: {len(df):,} markets ({len(df)/max(len(markets),1):.1%} fill rate)")
    if len(df) > 0:
        print(f"  Touched rate: {df['target_touched'].mean():.1%}")
        print(f"  DTE range: {df['dte'].min()} to {df['dte'].max()} days")
    return df


def main():
    print("="*70)
    print("BUILDING ALL MARKET TARGET DATASETS")
    print("="*70)
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    dd  = build_daily_direction_targets(con)
    dl  = build_daily_level_targets(con)
    rng = build_range_targets(con)
    mo  = build_monthly_targets(con)
    
    con.close()
    
    # Save
    FEAT_DIR.mkdir(exist_ok=True)
    if len(dd)  > 0: dd.to_parquet(FEAT_DIR / "targets_daily_direction.parquet", index=False)
    if len(dl)  > 0: dl.to_parquet(FEAT_DIR / "targets_daily_level.parquet", index=False)
    if len(rng) > 0: rng.to_parquet(FEAT_DIR / "targets_range.parquet", index=False)
    if len(mo)  > 0: mo.to_parquet(FEAT_DIR / "targets_monthly.parquet", index=False)
    
    print(f"\nSaved target files to data/features/:")
    print(f"  targets_daily_direction.parquet : {len(dd):,} rows")
    print(f"  targets_daily_level.parquet     : {len(dl):,} rows")
    print(f"  targets_range.parquet           : {len(rng):,} rows")
    print(f"  targets_monthly.parquet         : {len(mo):,} rows")
    
    return dd, dl, rng, mo

if __name__ == '__main__':
    main()
