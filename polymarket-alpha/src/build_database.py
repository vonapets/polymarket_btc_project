#!/usr/bin/env python3
"""Phase 1: Build DuckDB Database from Existing Data

This script:
1. Creates polymarket_alpha.duckdb
2. Loads markets.csv → filters crypto 15-min markets
3. Streams trades.csv → filters to 15-min crypto market trades only
4. Loads existing Binance data (OHLCV, funding, OI, etc.)
5. Loads cross-asset and macro Parquets
6. Generates data quality report

Designed to run on machines with limited RAM (16GB) by streaming large CSVs.
"""

import duckdb
import os
import sys
import time
from pathlib import Path
from datetime import datetime

# Paths
WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
BTC_DATA = WORKSPACE / "btc_market_arb" / "data" / "raw"

def create_database():
    """Create the DuckDB database and directory structure."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Remove old DB if exists
    if DB_PATH.exists():
        DB_PATH.unlink()
    
    con = duckdb.connect(str(DB_PATH))
    
    # Enable progress bar for large operations
    con.execute("SET enable_progress_bar = true")
    con.execute("SET threads = 4")
    
    return con

def load_markets(con):
    """Load markets.csv and create filtered views."""
    print("\n" + "="*60)
    print("STEP 1: Loading markets.csv")
    print("="*60)
    
    markets_path = WORKSPACE / "markets.csv"
    
    t0 = time.time()
    
    # Load all markets
    con.execute(f"""
        CREATE TABLE markets AS 
        SELECT * FROM read_csv_auto('{markets_path}', 
            sample_size=10000,
            ignore_errors=true
        )
    """)
    
    total = con.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
    print(f"  Loaded {total:,} markets in {time.time()-t0:.1f}s")
    
    # Show schema
    schema = con.execute("DESCRIBE markets").fetchall()
    print(f"  Columns: {', '.join(c[0] for c in schema)}")
    
    # Create crypto 15-min market IDs view
    con.execute("""
        CREATE TABLE crypto_15m_markets AS
        SELECT 
            id AS market_id,
            question,
            market_slug,
            answer1,
            answer2,
            token1,
            token2,
            condition_id,
            volume,
            closedTime,
            createdAt,
            CASE 
                WHEN LOWER(question) LIKE '%bitcoin%' OR LOWER(question) LIKE '%btc%' THEN 'BTC'
                WHEN LOWER(question) LIKE '%ethereum%' OR LOWER(question) LIKE '%eth%' THEN 'ETH'
                WHEN LOWER(question) LIKE '%solana%' OR LOWER(question) LIKE '%sol%' THEN 'SOL'
                WHEN LOWER(question) LIKE '%xrp%' THEN 'XRP'
                ELSE 'OTHER'
            END AS coin,
            CASE
                WHEN question LIKE '%15%' AND (question LIKE '%min%' OR question LIKE '%15m%') THEN '15m'
                WHEN question LIKE '%5%' AND question LIKE '%min%' THEN '5m'
                WHEN question LIKE '%1 hour%' OR question LIKE '%60%min%' THEN '1h'
                WHEN question LIKE '%4 hour%' OR question LIKE '%240%min%' THEN '4h'
                WHEN question LIKE '%24 hour%' OR question LIKE '%1440%min%' THEN '1d'
                ELSE 'daily_or_event'
            END AS timeframe
        FROM markets
        WHERE (
            LOWER(question) LIKE '%bitcoin%' OR LOWER(question) LIKE '%btc%' OR
            LOWER(question) LIKE '%ethereum%' OR LOWER(question) LIKE '%eth%' OR
            LOWER(question) LIKE '%solana%' OR LOWER(question) LIKE '%sol%' OR
            LOWER(question) LIKE '%xrp%'
        )
        AND (
            LOWER(question) LIKE '%up%' AND 
            (LOWER(question) LIKE '%down%' OR LOWER(question) LIKE '% or %')
        )
    """)
    
    # Stats
    stats = con.execute("""
        SELECT 
            coin,
            timeframe,
            COUNT(*) as count,
            MIN(closedTime) as earliest,
            MAX(closedTime) as latest
        FROM crypto_15m_markets
        GROUP BY coin, timeframe
        ORDER BY coin, timeframe
    """).fetchall()
    
    print(f"\n  Crypto Up/Down Markets Breakdown:")
    print(f"  {'Coin':<6} {'Timeframe':<15} {'Count':>8} {'Earliest':>12} {'Latest':>12}")
    print(f"  {'-'*55}")
    for row in stats:
        earliest = str(row[3])[:10] if row[3] else 'N/A'
        latest = str(row[4])[:10] if row[4] else 'N/A'
        print(f"  {row[0]:<6} {row[1]:<15} {row[2]:>8,} {earliest:>12} {latest:>12}")
    
    total_15m = con.execute("""
        SELECT COUNT(*) FROM crypto_15m_markets 
        WHERE timeframe IN ('15m', '5m')
    """).fetchone()[0]
    print(f"\n  Total short-duration crypto markets: {total_15m:,}")
    
    # Get market IDs for trade filtering
    market_ids = con.execute("""
        SELECT DISTINCT market_id FROM crypto_15m_markets
    """).fetchall()
    
    return [str(m[0]) for m in market_ids]

def load_trades(con, market_ids):
    """Stream trades.csv and filter to crypto markets only."""
    print("\n" + "="*60)
    print("STEP 2: Loading and filtering trades.csv (35 GB)")
    print("="*60)
    
    trades_path = WORKSPACE / "trades.csv"
    
    if not trades_path.exists():
        print("  ⚠️  trades.csv not found, skipping")
        return
    
    # Create the market ID filter set in DuckDB
    t0 = time.time()
    
    print(f"  Filtering {len(market_ids):,} crypto market IDs from ~207M trade rows...")
    print(f"  This will take several minutes for a 35GB file...")
    
    # DuckDB can efficiently filter during CSV scan
    con.execute(f"""
        CREATE TABLE crypto_trades AS
        SELECT t.*
        FROM read_csv_auto('{trades_path}', 
            sample_size=10000,
            ignore_errors=true,
            parallel=true
        ) t
        WHERE CAST(t.market_id AS VARCHAR) IN (
            SELECT CAST(market_id AS VARCHAR) FROM crypto_15m_markets
        )
    """)
    
    count = con.execute("SELECT COUNT(*) FROM crypto_trades").fetchone()[0]
    elapsed = time.time() - t0
    
    print(f"  Filtered to {count:,} crypto market trades in {elapsed:.0f}s")
    
    # Trade stats
    if count > 0:
        stats = con.execute("""
            SELECT 
                COUNT(*) as total_trades,
                COUNT(DISTINCT market_id) as unique_markets,
                MIN(timestamp) as earliest,
                MAX(timestamp) as latest,
                SUM(CAST(usd_amount AS DOUBLE)) as total_volume_usd,
                AVG(CAST(price AS DOUBLE)) as avg_price
            FROM crypto_trades
        """).fetchone()
        
        print(f"\n  Trade Statistics:")
        print(f"    Total trades: {stats[0]:,}")
        print(f"    Unique markets: {stats[1]:,}")
        print(f"    Date range: {str(stats[2])[:10]} to {str(stats[3])[:10]}")
        print(f"    Total volume: ${stats[4]:,.0f}" if stats[4] else "    Total volume: N/A")
        print(f"    Avg price: {stats[5]:.4f}" if stats[5] else "    Avg price: N/A")

def load_binance_data(con):
    """Load existing Binance data from btc_market_arb."""
    print("\n" + "="*60)
    print("STEP 3: Loading existing Binance exchange data")
    print("="*60)
    
    # BTC 4H OHLCV
    ohlcv_path = BTC_DATA / "btc_4h_ohlcv_complete.csv"
    if ohlcv_path.exists():
        con.execute(f"""
            CREATE TABLE btc_ohlcv_4h AS 
            SELECT * FROM read_csv_auto('{ohlcv_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_ohlcv_4h").fetchone()[0]
        minmax = con.execute("SELECT MIN(timestamp), MAX(timestamp) FROM btc_ohlcv_4h").fetchone()
        print(f"  ✅ btc_ohlcv_4h: {count:,} rows ({minmax[0]} to {minmax[1]})")
    
    # Funding rate
    funding_path = BTC_DATA / "binance" / "funding_rate.csv"
    if funding_path.exists():
        con.execute(f"""
            CREATE TABLE btc_funding_rate AS 
            SELECT * FROM read_csv_auto('{funding_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_funding_rate").fetchone()[0]
        print(f"  ✅ btc_funding_rate: {count:,} rows (⚠️ ends Oct 2023)")
    
    # Open interest
    oi_path = BTC_DATA / "binance" / "open_interest.csv"
    if oi_path.exists():
        con.execute(f"""
            CREATE TABLE btc_open_interest AS 
            SELECT * FROM read_csv_auto('{oi_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_open_interest").fetchone()[0]
        print(f"  ✅ btc_open_interest: {count:,} rows (⚠️ ends Oct 2023)")
    
    # Long/short ratio
    ls_path = BTC_DATA / "binance" / "long_short_ratio.csv"
    if ls_path.exists():
        con.execute(f"""
            CREATE TABLE btc_long_short_ratio AS 
            SELECT * FROM read_csv_auto('{ls_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_long_short_ratio").fetchone()[0]
        print(f"  ✅ btc_long_short_ratio: {count:,} rows (⚠️ ends Oct 2023)")
    
    # Taker buy/sell volume
    taker_path = BTC_DATA / "binance" / "taker_buy_sell_volume.csv"
    if taker_path.exists():
        con.execute(f"""
            CREATE TABLE btc_taker_volume AS 
            SELECT * FROM read_csv_auto('{taker_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_taker_volume").fetchone()[0]
        print(f"  ✅ btc_taker_volume: {count:,} rows (⚠️ ends Oct 2023)")

def load_cross_asset_data(con):
    """Load cross-asset Parquet files."""
    print("\n" + "="*60)
    print("STEP 4: Loading cross-asset and supplementary data")
    print("="*60)
    
    cross_dir = BTC_DATA / "cross_asset"
    if cross_dir.exists():
        # Combined cross-asset
        combined = cross_dir / "cross_asset_combined.parquet"
        if combined.exists():
            con.execute(f"""
                CREATE TABLE cross_asset_daily AS
                SELECT * FROM read_parquet('{combined}')
            """)
            count = con.execute("SELECT COUNT(*) FROM cross_asset_daily").fetchone()[0]
            cols = [c[0] for c in con.execute("DESCRIBE cross_asset_daily").fetchall()]
            print(f"  ✅ cross_asset_daily: {count:,} rows, columns: {', '.join(cols[:8])}")
    
    # Deribit DVOL
    dvol_path = BTC_DATA / "deribit" / "btc_dvol_daily.parquet"
    if dvol_path.exists():
        con.execute(f"""
            CREATE TABLE btc_dvol AS
            SELECT * FROM read_parquet('{dvol_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_dvol").fetchone()[0]
        print(f"  ✅ btc_dvol: {count:,} rows")
    
    # Macro events
    macro_path = BTC_DATA / "macro" / "macro_event_calendar.parquet" 
    if macro_path.exists():
        con.execute(f"""
            CREATE TABLE macro_events AS
            SELECT * FROM read_parquet('{macro_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM macro_events").fetchone()[0]
        print(f"  ✅ macro_events: {count:,} rows")
    
    # CoinMetrics on-chain
    onchain_path = BTC_DATA / "onchain" / "coinmetrics_btc_timeseries.parquet"
    if onchain_path.exists():
        con.execute(f"""
            CREATE TABLE btc_onchain AS
            SELECT * FROM read_parquet('{onchain_path}')
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_onchain").fetchone()[0]
        print(f"  ✅ btc_onchain: {count:,} rows")
    
    # Bracket markets
    bracket_path = BTC_DATA / "polymarket" / "btc_bracket_markets_2025.csv"
    if bracket_path.exists():
        con.execute(f"""
            CREATE TABLE btc_bracket_markets AS
            SELECT * FROM read_csv_auto('{bracket_path}', ignore_errors=true)
        """)
        count = con.execute("SELECT COUNT(*) FROM btc_bracket_markets").fetchone()[0]
        print(f"  ✅ btc_bracket_markets: {count:,} rows")

def generate_report(con):
    """Generate data quality report."""
    print("\n" + "="*60)
    print("STEP 5: Database Summary")
    print("="*60)
    
    tables = con.execute("""
        SELECT table_name, estimated_size 
        FROM duckdb_tables()
        ORDER BY estimated_size DESC
    """).fetchall()
    
    print(f"\n  {'Table':<30} {'Est. Size':>12}")
    print(f"  {'-'*44}")
    for t in tables:
        size_str = f"{t[1]:,} bytes" if t[1] else "N/A"
        print(f"  {t[0]:<30} {size_str:>12}")
    
    # Database file size
    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    print(f"\n  Database file: {DB_PATH}")
    print(f"  Database size: {db_size / (1024*1024):.1f} MB")
    
    # Table count
    print(f"  Total tables: {len(tables)}")

def main():
    print("=" * 60)
    print("PHASE 1: BUILDING DuckDB DATABASE")
    print(f"Time: {datetime.now().isoformat()}")
    print("=" * 60)
    
    # Create database
    con = create_database()
    
    # Step 1: Load markets
    market_ids = load_markets(con)
    
    # Step 2: Load and filter trades (this is the big one)
    load_trades(con, market_ids)
    
    # Step 3: Load Binance data
    load_binance_data(con)
    
    # Step 4: Load supplementary data
    load_cross_asset_data(con)
    
    # Step 5: Report
    generate_report(con)
    
    con.close()
    
    print(f"\n{'='*60}")
    print("DATABASE BUILD COMPLETE ✅")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
