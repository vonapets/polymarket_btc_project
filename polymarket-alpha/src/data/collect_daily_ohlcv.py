#!/usr/bin/env python3
"""collect_daily_ohlcv.py — BTC Daily OHLCV from Binance US (2022–present)

Needed for:
  - Model C (Daily Level): daily vol features, session returns
  - Model D (Range): daily vol regime, HAR-RV daily
  - Model E (Monthly): monthly vol forecast input
"""

import urllib.request, json, time, duckdb, pandas as pd
from pathlib import Path
from datetime import datetime, timezone

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH   = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
BASE_URL  = "https://api.binance.us/api/v3/klines"

def fetch_klines(symbol="BTCUSDT", interval="1d", start_ms=None, end_ms=None, limit=1000):
    url = f"{BASE_URL}?symbol={symbol}&interval={interval}&limit={limit}"
    if start_ms: url += f"&startTime={start_ms}"
    if end_ms:   url += f"&endTime={end_ms}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())

def main():
    print("Downloading BTC daily OHLCV 2022–present (Binance US)...")

    # Start from 2022-01-01
    start_ms = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms   = int(datetime.now(timezone.utc).timestamp() * 1000)

    all_candles = []
    cursor = start_ms

    while cursor < end_ms:
        try:
            candles = fetch_klines("BTCUSDT", "1d", start_ms=cursor, limit=1000)
            if not candles:
                break
            all_candles.extend(candles)
            cursor = candles[-1][0] + 86400_000  # next day
            print(f"  {len(all_candles)} candles ... latest: {datetime.fromtimestamp(candles[-1][0]/1000, tz=timezone.utc).date()}")
            if len(candles) < 1000:
                break
            time.sleep(0.2)
        except Exception as e:
            print(f"  Error: {e}, retrying in 5s...")
            time.sleep(5)

    df = pd.DataFrame(all_candles, columns=[
        'open_time','open','high','low','close','volume',
        'close_time','quote_volume','trades',
        'taker_buy_base','taker_buy_quote','ignore'
    ])
    df['date'] = pd.to_datetime(df['open_time'], unit='ms', utc=True).dt.date
    for col in ['open','high','low','close','volume','quote_volume','taker_buy_base','taker_buy_quote']:
        df[col] = df[col].astype(float)
    df['trades'] = df['trades'].astype(int)
    df = df.drop_duplicates('date').sort_values('date').reset_index(drop=True)

    print(f"\n  Total candles: {len(df):,} — {df['date'].min()} to {df['date'].max()}")

    # Compute session-level returns (rough Asia/London/NY using daily OHLCV)
    df['return_1d']   = df['close'].pct_change()
    df['return_5d']   = df['close'].pct_change(5)
    df['return_20d']  = df['close'].pct_change(20)
    df['hl_range_1d'] = (df['high'] - df['low']) / df['close']
    df['volume_ma20'] = df['volume'].rolling(20, min_periods=5).mean()
    df['volume_ratio']= df['volume'] / df['volume_ma20']

    # Daily realized vol
    for w in [5, 20, 60]:
        df[f'rv_{w}d'] = df['return_1d'].rolling(w, min_periods=max(2, w//2)).std() * (w**0.5)

    # Day of week
    df['dow'] = pd.to_datetime(df['date']).dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['is_monday'] = (df['dow'] == 0).astype(int)
    df['is_friday'] = (df['dow'] == 4).astype(int)

    # Taker buy ratio
    df['taker_buy_ratio_1d'] = df['taker_buy_base'] / df['volume'].replace(0, float('nan'))

    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS btc_ohlcv_daily")
    con.execute("CREATE TABLE btc_ohlcv_daily AS SELECT * FROM df")
    n = con.execute("SELECT COUNT(*) FROM btc_ohlcv_daily").fetchone()[0]
    print(f"  Saved to DuckDB btc_ohlcv_daily: {n:,} rows")
    con.close()

    return df

if __name__ == '__main__':
    main()
