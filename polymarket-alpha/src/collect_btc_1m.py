#!/usr/bin/env python3
"""Phase 1: Collect BTC 1-minute OHLCV from Binance.US API.

Binance.com blocked (HTTP 451 — US geo-restricted).
Binance.US api works and has BTCUSD spot data.

Note: Binance.US does NOT have Futures API, so no funding rate,
open interest, or long/short ratio. Those will come from 
alternative sources (CryptoCompare, Coinalyze, etc.) later.

This script collects the most critical missing data:
BTC 1-minute OHLCV for feature engineering.
"""

import urllib.request
import json
import time
import os
import csv
from pathlib import Path
from datetime import datetime, timedelta

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
RAW_DIR = WORKSPACE / "polymarket-alpha" / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://api.binance.us/api/v3/klines"
SYMBOL = "BTCUSD"
INTERVAL = "1m"
LIMIT = 1000  # Max per request

def fetch_klines(start_time_ms, end_time_ms=None):
    """Fetch klines from Binance.US."""
    url = f"{BASE_URL}?symbol={SYMBOL}&interval={INTERVAL}&startTime={start_time_ms}&limit={LIMIT}"
    if end_time_ms:
        url += f"&endTime={end_time_ms}"
    
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'
    })
    
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode())

def collect_btc_1m_ohlcv(start_date, end_date=None):
    """Collect BTC 1-minute OHLCV from Binance.US.
    
    Args:
        start_date: datetime, start of collection
        end_date: datetime, end of collection (default: now)
    """
    if end_date is None:
        end_date = datetime.utcnow()
    
    start_ts = int(start_date.timestamp() * 1000)
    end_ts = int(end_date.timestamp() * 1000)
    
    total_minutes = (end_ts - start_ts) / 60000
    total_requests = int(total_minutes / LIMIT) + 1
    
    print(f"  Collecting BTC 1-min OHLCV")
    print(f"  Period: {start_date.date()} to {end_date.date()}")
    print(f"  Estimated: {int(total_minutes):,} candles in ~{total_requests} requests")
    
    output_path = RAW_DIR / "btc_1m_ohlcv.csv"
    
    current_ts = start_ts
    total_rows = 0
    request_count = 0
    errors = 0
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 
            'taker_buy_base', 'taker_buy_quote'
        ])
        
        while current_ts < end_ts:
            try:
                data = fetch_klines(current_ts)
                
                if not data:
                    print(f"  No data returned at {datetime.fromtimestamp(current_ts/1000)}")
                    break
                
                for candle in data:
                    writer.writerow([
                        candle[0],   # timestamp
                        candle[1],   # open
                        candle[2],   # high
                        candle[3],   # low
                        candle[4],   # close
                        candle[5],   # volume
                        candle[6],   # close_time
                        candle[7],   # quote_volume
                        candle[8],   # trades
                        candle[9],   # taker_buy_base
                        candle[10],  # taker_buy_quote
                    ])
                    total_rows += 1
                
                current_ts = data[-1][0] + 60000  # Next minute after last candle
                request_count += 1
                errors = 0  # Reset error counter on success
                
                # Progress reporting
                if request_count % 20 == 0:
                    pct = (current_ts - start_ts) / (end_ts - start_ts) * 100
                    current_date = datetime.fromtimestamp(current_ts / 1000).strftime('%Y-%m-%d %H:%M')
                    file_size = os.path.getsize(output_path) / (1024 * 1024)
                    print(f"  {pct:5.1f}% | {total_rows:>8,} candles | {current_date} | {file_size:.1f} MB")
                
                # Rate limiting: Binance.US allows 1200 req/min
                time.sleep(0.15)  # ~400 req/min, safe margin
                
            except Exception as e:
                errors += 1
                if errors > 5:
                    print(f"  Too many consecutive errors, stopping. Last error: {e}")
                    break
                print(f"  Error (attempt {errors}): {e}")
                time.sleep(2 ** errors)  # Exponential backoff
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n  ✅ Complete: {total_rows:,} candles saved to btc_1m_ohlcv.csv ({file_size:.1f} MB)")
    print(f"  Requests made: {request_count}")
    
    return output_path, total_rows

def load_into_duckdb(csv_path, total_rows):
    """Load the collected CSV into DuckDB."""
    import duckdb
    
    db_path = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
    con = duckdb.connect(str(db_path))
    
    print(f"\n  Loading into DuckDB...")
    con.execute(f"""
        CREATE OR REPLACE TABLE btc_ohlcv_1m AS
        SELECT 
            CAST(timestamp AS BIGINT) as timestamp,
            CAST(open AS DOUBLE) as open,
            CAST(high AS DOUBLE) as high,
            CAST(low AS DOUBLE) as low, 
            CAST(close AS DOUBLE) as close,
            CAST(volume AS DOUBLE) as volume,
            CAST(quote_volume AS DOUBLE) as quote_volume,
            CAST(trades AS INTEGER) as trades,
            CAST(taker_buy_base AS DOUBLE) as taker_buy_base,
            CAST(taker_buy_quote AS DOUBLE) as taker_buy_quote,
            -- Computed columns
            EPOCH_MS(CAST(timestamp AS BIGINT)) as datetime,
            (CAST(close AS DOUBLE) - CAST(open AS DOUBLE)) / CAST(open AS DOUBLE) as return_1m
        FROM read_csv_auto('{csv_path}')
    """)
    
    count = con.execute("SELECT COUNT(*) FROM btc_ohlcv_1m").fetchone()[0]
    date_range = con.execute("""
        SELECT MIN(datetime), MAX(datetime) FROM btc_ohlcv_1m
    """).fetchone()
    
    print(f"  ✅ btc_ohlcv_1m table: {count:,} rows")
    print(f"  Date range: {date_range[0]} to {date_range[1]}")
    
    # Quick sanity check
    stats = con.execute("""
        SELECT 
            AVG(close) as avg_price,
            MIN(close) as min_price,
            MAX(close) as max_price,
            AVG(volume) as avg_volume,
            COUNT(DISTINCT DATE_TRUNC('day', datetime)) as trading_days
        FROM btc_ohlcv_1m
    """).fetchone()
    
    print(f"\n  Sanity check:")
    print(f"    Avg price: ${stats[0]:,.2f}")
    print(f"    Price range: ${stats[1]:,.2f} - ${stats[2]:,.2f}")
    print(f"    Avg volume/min: {stats[3]:.4f} BTC")
    print(f"    Trading days: {stats[4]}")
    
    # Show all tables
    print(f"\n  All DuckDB tables:")
    tables = con.execute("SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall()
    for t in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {t[0]}").fetchone()[0]
        print(f"    {t[0]:<35} {cnt:>12,} rows")
    
    db_size = db_path.stat().st_size / (1024*1024)
    print(f"\n  Database size: {db_size:.1f} MB")
    
    con.close()

def main():
    print("="*60)
    print("PHASE 1: BTC 1-MIN OHLCV COLLECTION (Binance.US)")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*60)
    
    # Collect 12 months of 1-min data
    # Polymarket crypto markets started ~Feb 2025
    # Collect from Jan 2025 for buffer
    start = datetime(2025, 1, 1)
    
    csv_path, total_rows = collect_btc_1m_ohlcv(start)
    
    if total_rows > 0:
        load_into_duckdb(csv_path, total_rows)
    
    print(f"\n{'='*60}")
    print("BTC 1-MIN OHLCV COLLECTION COMPLETE ✅")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
