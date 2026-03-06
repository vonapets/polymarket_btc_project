#!/usr/bin/env python3
"""Phase 1: Classify market timeframes and collect fresh exchange data.

Updates DuckDB with proper timeframe classifications and collects
Binance data to fill the Oct 2023 – present gap.
"""

import duckdb
import os
import json
import time
from pathlib import Path
from datetime import datetime, timedelta
import urllib.request

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
RAW_DIR = WORKSPACE / "polymarket-alpha" / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def classify_timeframes(con):
    """Add proper timeframe classification based on market question patterns."""
    print("\n" + "="*60)
    print("STEP 1: Classifying market timeframes")
    print("="*60)
    
    # Update timeframe based on question patterns
    con.execute("""
        ALTER TABLE crypto_15m_markets ADD COLUMN IF NOT EXISTS 
            inferred_timeframe VARCHAR
    """)
    
    # Classify by question patterns  
    con.execute("""
        UPDATE crypto_15m_markets SET inferred_timeframe = 
        CASE
            -- Explicit 15-min windows: "10:00AM-10:15AM" or "3:15PM-3:30PM"
            WHEN question SIMILAR TO '%[0-9]:[0-9][0-9](AM|PM|am|pm)[- ]*[0-9]:[0-9][0-9](AM|PM|am|pm)%'
            THEN '15m'
            -- 5-min windows: "10:00AM-10:05AM"
            WHEN question SIMILAR TO '%[0-9]:[0-9]0(AM|PM|am|pm)[- ]*[0-9]:[0-9]5(AM|PM|am|pm)%'  
                 OR question SIMILAR TO '%[0-9]:[0-9]5(AM|PM|am|pm)[- ]*[0-9]:[0-9]0(AM|PM|am|pm)%'
            THEN '5m'
            -- Hourly: "5PM ET" (no range)
            WHEN (question LIKE '%AM ET%' OR question LIKE '%PM ET%' 
                  OR question LIKE '%AM%ET%' OR question LIKE '%PM%ET%')
                 AND question NOT LIKE '%-%AM%' AND question NOT LIKE '%-%PM%'
            THEN '1h'
            -- Noon references
            WHEN question LIKE '%noon%' AND question NOT LIKE '%-%'
            THEN 'daily'
            -- Daily: "Up or Down on May 24?" (no time)
            WHEN question NOT LIKE '%AM%' AND question NOT LIKE '%PM%'
                 AND question NOT LIKE '%am%' AND question NOT LIKE '%pm%'
                 AND question NOT LIKE '%noon%'
            THEN 'daily'
            ELSE 'unknown'
        END
    """)
    
    # Show classification results
    stats = con.execute("""
        SELECT 
            inferred_timeframe,
            coin,
            COUNT(*) as cnt,
            SUM(CAST(volume AS DOUBLE)) as vol
        FROM crypto_15m_markets
        GROUP BY inferred_timeframe, coin
        ORDER BY inferred_timeframe, coin
    """).fetchall()
    
    print(f"\n  {'Timeframe':<12} {'Coin':<6} {'Markets':>8} {'Volume':>15}")
    print(f"  {'-'*45}")
    for s in stats:
        print(f"  {s[0]:<12} {s[1]:<6} {s[2]:>8,} ${s[3]:>13,.0f}")
    
    # Summary
    totals = con.execute("""
        SELECT inferred_timeframe, COUNT(*) as cnt
        FROM crypto_15m_markets
        GROUP BY inferred_timeframe
        ORDER BY cnt DESC
    """).fetchall()
    print(f"\n  Classification totals:")
    for t in totals:
        print(f"    {t[0]}: {t[1]:,}")


def collect_binance_funding_rate(start_ts=None):
    """Collect BTC funding rate from Binance Futures API."""
    print("\n" + "="*60)
    print("STEP 2: Collecting BTC funding rate from Binance")
    print("="*60)
    
    # Start from where existing data ends (Oct 2023) or earlier
    if start_ts is None:
        start_ts = 1696579200000  # Oct 6, 2023 (last existing data)
    
    end_ts = int(datetime.now().timestamp() * 1000)
    
    all_data = []
    current = start_ts
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/fapi/v1/fundingRate"
               f"?symbol=BTCUSDT&startTime={current}&limit=1000")
        
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            
            if not data:
                break
            
            all_data.extend(data)
            current = data[-1]['fundingTime'] + 1
            print(f"  Fetched {len(all_data)} records (to {datetime.fromtimestamp(current/1000).date()})")
            time.sleep(0.2)  # Rate limit
            
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if all_data:
        # Save to CSV
        output_path = RAW_DIR / "binance_funding_rate_fresh.csv"
        with open(output_path, 'w') as f:
            f.write("timestamp,funding_rate,funding_time,mark_price\n")
            for d in all_data:
                f.write(f"{d['fundingTime']},{d['fundingRate']},{d['fundingTime']},{d.get('markPrice','')}\n")
        
        print(f"  Saved {len(all_data)} records to {output_path.name}")
        return str(output_path)
    
    return None


def collect_binance_klines_1m(symbol="BTCUSDT", months_back=12):
    """Collect BTC 1-minute klines from Binance.
    
    Uses the REST API with 1000 candle limit per request.
    For 1-min candles, 1000 candles = ~16.7 hours.
    """
    print("\n" + "="*60)
    print(f"STEP 3: Collecting BTC 1-minute OHLCV from Binance")
    print("="*60)
    
    end_ts = int(datetime.now().timestamp() * 1000)
    start_date = datetime.now() - timedelta(days=30 * months_back)
    start_ts = int(start_date.timestamp() * 1000)
    
    all_data = []
    current = start_ts
    request_count = 0
    
    print(f"  Collecting from {start_date.date()} to {datetime.now().date()}")
    print(f"  Estimated requests: ~{(end_ts - start_ts) // (1000 * 60 * 1000)}")
    
    while current < end_ts:
        url = (f"https://api.binance.com/api/v3/klines"
               f"?symbol={symbol}&interval=1m&startTime={current}&limit=1000")
        
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            
            if not data:
                break
            
            all_data.extend(data)
            current = data[-1][0] + 60000  # Next minute
            request_count += 1
            
            if request_count % 50 == 0:
                days_done = (current - start_ts) / (86400 * 1000)
                days_total = (end_ts - start_ts) / (86400 * 1000)
                pct = days_done / days_total * 100
                print(f"  {pct:.1f}% - {len(all_data):,} candles ({datetime.fromtimestamp(current/1000).date()})")
            
            # Rate limit: 1200 requests/min, be conservative
            if request_count % 10 == 0:
                time.sleep(0.5)
            
        except Exception as e:
            print(f"  Error at {datetime.fromtimestamp(current/1000)}: {e}")
            time.sleep(2)
            continue
    
    if all_data:
        # Save to CSV
        output_path = RAW_DIR / "btc_1m_ohlcv.csv"
        with open(output_path, 'w') as f:
            f.write("timestamp,open,high,low,close,volume,close_time,quote_volume,trades,taker_buy_base,taker_buy_quote\n")
            for k in all_data:
                f.write(f"{k[0]},{k[1]},{k[2]},{k[3]},{k[4]},{k[5]},{k[6]},{k[7]},{k[8]},{k[9]},{k[10]}\n")
        
        print(f"  Saved {len(all_data):,} candles to {output_path.name}")
        print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")
        return str(output_path)
    
    return None


def collect_binance_oi(start_ts=None):
    """Collect BTC open interest from Binance Futures."""
    print("\n" + "="*60)
    print("STEP 4: Collecting BTC open interest from Binance")
    print("="*60)
    
    if start_ts is None:
        start_ts = 1696601700000  # Oct 6, 2023
    
    end_ts = int(datetime.now().timestamp() * 1000)
    all_data = []
    current = start_ts
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/futures/data/openInterestHist"
               f"?symbol=BTCUSDT&period=5m&startTime={current}&limit=500")
        
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            
            if not data:
                break
            
            all_data.extend(data)
            current = data[-1]['timestamp'] + 1
            
            if len(all_data) % 5000 == 0:
                print(f"  Fetched {len(all_data)} records (to {datetime.fromtimestamp(current/1000).date()})")
            
            time.sleep(0.3)
            
        except Exception as e:
            print(f"  Error: {e}")
            time.sleep(2)
            break
    
    if all_data:
        output_path = RAW_DIR / "btc_open_interest_fresh.csv"
        with open(output_path, 'w') as f:
            f.write("timestamp,sum_open_interest,sum_open_interest_value\n")
            for d in all_data:
                f.write(f"{d['timestamp']},{d['sumOpenInterest']},{d['sumOpenInterestValue']}\n")
        
        print(f"  Saved {len(all_data)} records to {output_path.name}")
        return str(output_path)
    
    return None


def collect_binance_long_short(start_ts=None):
    """Collect BTC long/short ratio from Binance Futures."""
    print("\n" + "="*60)
    print("STEP 5: Collecting BTC long/short ratio from Binance")
    print("="*60)
    
    if start_ts is None:
        start_ts = 1696601700000
    
    end_ts = int(datetime.now().timestamp() * 1000)
    all_data = []
    current = start_ts
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
               f"?symbol=BTCUSDT&period=5m&startTime={current}&limit=500")
        
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            
            if not data:
                break
            
            all_data.extend(data)
            current = data[-1]['timestamp'] + 1
            
            if len(all_data) % 5000 == 0:
                print(f"  Fetched {len(all_data)} records")
            
            time.sleep(0.3)
            
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if all_data:
        output_path = RAW_DIR / "btc_long_short_fresh.csv"
        with open(output_path, 'w') as f:
            f.write("timestamp,long_short_ratio,long_account,short_account\n")
            for d in all_data:
                f.write(f"{d['timestamp']},{d['longShortRatio']},{d['longAccount']},{d['shortAccount']}\n")
        
        print(f"  Saved {len(all_data)} records to {output_path.name}")
        return str(output_path)
    
    return None


def load_fresh_data(con):
    """Load freshly collected data into DuckDB."""
    print("\n" + "="*60)
    print("STEP 6: Loading fresh data into DuckDB")
    print("="*60)
    
    # Funding rate
    funding_path = RAW_DIR / "binance_funding_rate_fresh.csv"
    if funding_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_funding_rate_fresh AS
            SELECT * FROM read_csv_auto('{funding_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_funding_rate_fresh").fetchone()[0]
        print(f"  ✅ btc_funding_rate_fresh: {count:,} rows")
    
    # 1-minute OHLCV
    ohlcv_path = RAW_DIR / "btc_1m_ohlcv.csv"
    if ohlcv_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_ohlcv_1m AS
            SELECT * FROM read_csv_auto('{ohlcv_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_ohlcv_1m").fetchone()[0]
        print(f"  ✅ btc_ohlcv_1m: {count:,} rows")
    
    # Open interest
    oi_path = RAW_DIR / "btc_open_interest_fresh.csv"
    if oi_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_open_interest_fresh AS
            SELECT * FROM read_csv_auto('{oi_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_open_interest_fresh").fetchone()[0]
        print(f"  ✅ btc_open_interest_fresh: {count:,} rows")
    
    # Long/short
    ls_path = RAW_DIR / "btc_long_short_fresh.csv"
    if ls_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_long_short_fresh AS
            SELECT * FROM read_csv_auto('{ls_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_long_short_fresh").fetchone()[0]
        print(f"  ✅ btc_long_short_fresh: {count:,} rows")


def final_report(con):
    """Generate final data report."""
    print("\n" + "="*60)
    print("FINAL DATABASE REPORT")
    print("="*60)
    
    tables = con.execute("""
        SELECT table_name 
        FROM duckdb_tables()
        ORDER BY table_name
    """).fetchall()
    
    for t in tables:
        name = t[0]
        count = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"  {name:<35} {count:>12,} rows")
    
    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    print(f"\n  Database size: {db_size / (1024*1024):.1f} MB")


def main():
    print("="*60)
    print("PHASE 1: DATA CLASSIFICATION & EXCHANGE DATA COLLECTION")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*60)
    
    con = duckdb.connect(str(DB_PATH))
    
    # Step 1: Classify timeframes
    classify_timeframes(con)
    
    con.close()
    
    # Steps 2-5: Collect fresh Binance data (network calls)
    collect_binance_funding_rate()
    collect_binance_klines_1m(months_back=12)
    collect_binance_oi()
    collect_binance_long_short()
    
    # Step 6: Load into DuckDB
    con = duckdb.connect(str(DB_PATH))
    load_fresh_data(con)
    final_report(con)
    con.close()
    
    print(f"\n{'='*60}")
    print("DATA COLLECTION COMPLETE ✅")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
