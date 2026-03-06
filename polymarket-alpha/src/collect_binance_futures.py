#!/usr/bin/env python3
"""Phase 1: Collect ALL missing Binance Futures data via VPN.

Collects:
1. BTC funding rate (Oct 2023 – present)
2. BTC open interest 5m (Oct 2023 – present) 
3. BTC long/short ratio 5m (Oct 2023 – present)
4. BTC taker buy/sell volume 5m (Oct 2023 – present)

All via fapi.binance.com (requires VPN from US).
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
DB_PATH = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"

# Start from where existing data ends
FUNDING_START = 1696579200000   # Oct 6 2023 (last existing ts)
OI_START = 1696601700000        # Oct 6 2023
LS_START = 1696601700000
TAKER_START = 1696601700000


def fetch_json(url, max_retries=3):
    """Fetch JSON from URL with retries."""
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def collect_funding_rate():
    """Collect BTC perpetual funding rate."""
    print("\n" + "="*60)
    print("1/4: Collecting BTC funding rate")
    print("="*60)
    
    all_data = []
    current = FUNDING_START
    end_ts = int(datetime.now().timestamp() * 1000)
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/fapi/v1/fundingRate"
               f"?symbol=BTCUSDT&startTime={current}&limit=1000")
        
        try:
            data = fetch_json(url)
            if not data:
                break
            all_data.extend(data)
            current = data[-1]['fundingTime'] + 1
            
            if len(all_data) % 1000 == 0:
                dt = datetime.fromtimestamp(current/1000)
                print(f"  {len(all_data):>6,} records (to {dt.date()})")
            
            time.sleep(0.15)
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if all_data:
        path = RAW_DIR / "btc_funding_rate_fresh.csv"
        with open(path, 'w') as f:
            f.write("timestamp,funding_rate,mark_price\n")
            for d in all_data:
                f.write(f"{d['fundingTime']},{d['fundingRate']},{d.get('markPrice','')}\n")
        print(f"  ✅ Saved {len(all_data):,} records ({os.path.getsize(path)/1024:.0f} KB)")
        return str(path)
    return None


def collect_open_interest():
    """Collect BTC open interest (5-min intervals)."""
    print("\n" + "="*60)
    print("2/4: Collecting BTC open interest (5m)")
    print("="*60)
    
    all_data = []
    current = OI_START
    end_ts = int(datetime.now().timestamp() * 1000)
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/futures/data/openInterestHist"
               f"?symbol=BTCUSDT&period=5m&startTime={current}&limit=500")
        
        try:
            data = fetch_json(url)
            if not data:
                break
            all_data.extend(data)
            current = data[-1]['timestamp'] + 1
            
            if len(all_data) % 5000 == 0:
                dt = datetime.fromtimestamp(current/1000)
                print(f"  {len(all_data):>8,} records (to {dt.date()})")
            
            time.sleep(0.2)
        except Exception as e:
            print(f"  Error at {datetime.fromtimestamp(current/1000)}: {e}")
            time.sleep(2)
            break
    
    if all_data:
        path = RAW_DIR / "btc_open_interest_fresh.csv"
        with open(path, 'w') as f:
            f.write("timestamp,sum_open_interest,sum_open_interest_value\n")
            for d in all_data:
                f.write(f"{d['timestamp']},{d['sumOpenInterest']},{d['sumOpenInterestValue']}\n")
        print(f"  ✅ Saved {len(all_data):,} records ({os.path.getsize(path)/(1024*1024):.1f} MB)")
        return str(path)
    return None


def collect_long_short_ratio():
    """Collect BTC global long/short account ratio (5-min)."""
    print("\n" + "="*60)
    print("3/4: Collecting BTC long/short ratio (5m)")
    print("="*60)
    
    all_data = []
    current = LS_START
    end_ts = int(datetime.now().timestamp() * 1000)
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
               f"?symbol=BTCUSDT&period=5m&startTime={current}&limit=500")
        
        try:
            data = fetch_json(url)
            if not data:
                break
            all_data.extend(data)
            current = data[-1]['timestamp'] + 1
            
            if len(all_data) % 5000 == 0:
                dt = datetime.fromtimestamp(current/1000)
                print(f"  {len(all_data):>8,} records (to {dt.date()})")
            
            time.sleep(0.2)
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if all_data:
        path = RAW_DIR / "btc_long_short_fresh.csv"
        with open(path, 'w') as f:
            f.write("timestamp,long_short_ratio,long_account,short_account\n")
            for d in all_data:
                f.write(f"{d['timestamp']},{d['longShortRatio']},{d['longAccount']},{d['shortAccount']}\n")
        print(f"  ✅ Saved {len(all_data):,} records ({os.path.getsize(path)/(1024*1024):.1f} MB)")
        return str(path)
    return None


def collect_taker_volume():
    """Collect BTC taker buy/sell volume ratio (5-min)."""
    print("\n" + "="*60)
    print("4/4: Collecting BTC taker buy/sell volume (5m)")
    print("="*60)
    
    all_data = []
    current = TAKER_START
    end_ts = int(datetime.now().timestamp() * 1000)
    
    while current < end_ts:
        url = (f"https://fapi.binance.com/futures/data/takerlongshortRatio"
               f"?symbol=BTCUSDT&period=5m&startTime={current}&limit=500")
        
        try:
            data = fetch_json(url)
            if not data:
                break
            all_data.extend(data)
            current = data[-1]['timestamp'] + 1
            
            if len(all_data) % 5000 == 0:
                dt = datetime.fromtimestamp(current/1000)
                print(f"  {len(all_data):>8,} records (to {dt.date()})")
            
            time.sleep(0.2)
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if all_data:
        path = RAW_DIR / "btc_taker_volume_fresh.csv"
        with open(path, 'w') as f:
            f.write("timestamp,buy_sell_ratio,buy_vol,sell_vol\n")
            for d in all_data:
                f.write(f"{d['timestamp']},{d['buySellRatio']},{d['buyVol']},{d['sellVol']}\n")
        print(f"  ✅ Saved {len(all_data):,} records ({os.path.getsize(path)/(1024*1024):.1f} MB)")
        return str(path)
    return None


def load_all_into_duckdb():
    """Load all fresh data into DuckDB, merging with existing."""
    import duckdb
    
    print("\n" + "="*60)
    print("Loading fresh data into DuckDB")
    print("="*60)
    
    con = duckdb.connect(str(DB_PATH))
    
    files_loaded = 0
    
    # Funding rate — merge old + new
    funding_path = RAW_DIR / "btc_funding_rate_fresh.csv"
    if funding_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_funding_rate_combined AS
            SELECT timestamp, funding_rate FROM btc_funding_rate
            UNION ALL
            SELECT CAST(timestamp AS BIGINT) as timestamp, 
                   CAST(funding_rate AS DOUBLE) as funding_rate 
            FROM read_csv_auto('{funding_path}')
        """)
        con.execute("DROP TABLE IF EXISTS btc_funding_rate")
        con.execute("ALTER TABLE btc_funding_rate_combined RENAME TO btc_funding_rate")
        count = con.execute("SELECT COUNT(*) FROM btc_funding_rate").fetchone()[0]
        minmax = con.execute("SELECT MIN(EPOCH_MS(timestamp)), MAX(EPOCH_MS(timestamp)) FROM btc_funding_rate").fetchone()
        print(f"  ✅ btc_funding_rate: {count:,} rows ({minmax[0]} to {minmax[1]})")
        files_loaded += 1
    
    # Open interest — merge
    oi_path = RAW_DIR / "btc_open_interest_fresh.csv"
    if oi_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_open_interest_combined AS
            SELECT * FROM btc_open_interest
            UNION ALL
            SELECT 
                CAST(timestamp AS BIGINT),
                CAST(sum_open_interest AS DOUBLE),
                CAST(sum_open_interest_value AS DOUBLE)
            FROM read_csv_auto('{oi_path}')
        """)
        con.execute("DROP TABLE IF EXISTS btc_open_interest")
        con.execute("ALTER TABLE btc_open_interest_combined RENAME TO btc_open_interest")
        count = con.execute("SELECT COUNT(*) FROM btc_open_interest").fetchone()[0]
        print(f"  ✅ btc_open_interest: {count:,} rows")
        files_loaded += 1
    
    # Long/short — merge
    ls_path = RAW_DIR / "btc_long_short_fresh.csv"
    if ls_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_long_short_combined AS
            SELECT * FROM btc_long_short_ratio
            UNION ALL
            SELECT 
                CAST(timestamp AS BIGINT),
                CAST(long_short_ratio AS DOUBLE),
                CAST(long_account AS DOUBLE),
                CAST(short_account AS DOUBLE)
            FROM read_csv_auto('{ls_path}')
        """)
        con.execute("DROP TABLE IF EXISTS btc_long_short_ratio")
        con.execute("ALTER TABLE btc_long_short_combined RENAME TO btc_long_short_ratio")
        count = con.execute("SELECT COUNT(*) FROM btc_long_short_ratio").fetchone()[0]
        print(f"  ✅ btc_long_short_ratio: {count:,} rows")
        files_loaded += 1
    
    # Taker volume — merge
    taker_path = RAW_DIR / "btc_taker_volume_fresh.csv"
    if taker_path.exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE btc_taker_combined AS
            SELECT * FROM btc_taker_volume
            UNION ALL
            SELECT 
                CAST(timestamp AS BIGINT),
                CAST(buy_sell_ratio AS DOUBLE),
                CAST(buy_vol AS DOUBLE),
                CAST(sell_vol AS DOUBLE)
            FROM read_csv_auto('{taker_path}')
        """)
        con.execute("DROP TABLE IF EXISTS btc_taker_volume")
        con.execute("ALTER TABLE btc_taker_combined RENAME TO btc_taker_volume")
        count = con.execute("SELECT COUNT(*) FROM btc_taker_volume").fetchone()[0]
        print(f"  ✅ btc_taker_volume: {count:,} rows")
        files_loaded += 1
    
    # Final report
    print(f"\n  === FINAL DATABASE STATE ===")
    tables = con.execute("SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall()
    for t in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {t[0]}").fetchone()[0]
        print(f"    {t[0]:<35} {cnt:>12,} rows")
    
    db_size = DB_PATH.stat().st_size / (1024*1024)
    print(f"\n  Database size: {db_size:.1f} MB")
    print(f"  Files loaded: {files_loaded}")
    
    con.close()


def main():
    print("="*60)
    print("BINANCE FUTURES DATA COLLECTION (VPN)")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*60)
    
    t0 = time.time()
    
    collect_funding_rate()
    collect_open_interest()
    collect_long_short_ratio()
    collect_taker_volume()
    load_all_into_duckdb()
    
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"ALL COLLECTION COMPLETE in {elapsed:.0f}s ✅")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
