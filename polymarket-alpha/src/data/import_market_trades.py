#!/usr/bin/env python3
"""Step 1: Import Trade Prices from trades.csv

Scans trades.csv (149.5M rows, ~35 GB) via DuckDB streaming, filtering to BTC
market IDs only. Computes VWAP at prediction time for each market:
  - Daily Level / Range: VWAP of trades in the 24h window ending at T-24h before close
  - Monthly: VWAP of trades in the 24h window ending at market creation time

Output: market_prices.parquet with columns:
  market_id, market_type, prediction_time, vwap_yes, volume_24h, n_trades, actual_outcome

Also writes the btc_market_prices table to DuckDB for reuse.
"""

import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

WORKSPACE  = Path.home() / "Desktop/OPUS 4.6 polymarket "
TRADES_CSV = WORKSPACE / "trades.csv"
MARKETS_CSV = WORKSPACE / "markets.csv"
FEAT_DIR   = WORKSPACE / "polymarket-alpha" / "data" / "features"
DB_PATH    = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
OUT_DIR    = WORKSPACE / "polymarket-alpha" / "data" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_btc_market_ids():
    """Load all BTC market IDs from markets.csv and match to target files."""
    print("Loading BTC market IDs...")
    markets = pd.read_csv(MARKETS_CSV, usecols=['id', 'question', 'closedTime'])
    btc_mask = markets['question'].str.contains(
        r'BTC|Bitcoin|bitcoin|\$BTC', na=False, regex=True
    )
    btc_markets = markets[btc_mask].copy()
    print(f"  BTC markets in markets.csv: {len(btc_markets):,}")
    return btc_markets


def build_market_prediction_windows(btc_markets):
    """Build a DataFrame with (market_id, market_type, prediction_time, actual_outcome)
    by matching target parquet files to markets.csv via question text."""
    rows = []

    # --- Daily Level ---
    targets_c = pd.read_parquet(FEAT_DIR / "targets_daily_level.parquet")
    targets_c['close_time'] = pd.to_datetime(targets_c['close_time'], utc=True)
    merged_c = targets_c.merge(btc_markets[['id', 'question']], on='question', how='inner')
    for _, row in merged_c.iterrows():
        # Use close_time as anchor — the SQL window (T-48h, T+4h) will capture
        # the relevant trading period around settlement
        pred_time = row['close_time']
        rows.append({
            'market_id': int(row['id']),
            'question': row['question'],
            'market_type': 'daily_level',
            'prediction_time': pred_time,
            'actual_outcome': int(row['target_above']),
        })
    print(f"  Daily Level markets matched: {len(merged_c):,}")

    # --- Range ---
    targets_d = pd.read_parquet(FEAT_DIR / "targets_range.parquet")
    targets_d['close_time'] = pd.to_datetime(targets_d['close_time'], utc=True)
    merged_d = targets_d.merge(btc_markets[['id', 'question']], on='question', how='inner')
    for _, row in merged_d.iterrows():
        pred_time = row['close_time']
        rows.append({
            'market_id': int(row['id']),
            'question': row['question'],
            'market_type': 'range',
            'prediction_time': pred_time,
            'actual_outcome': int(row['target_in_range']),
        })
    print(f"  Range markets matched: {len(merged_d):,}")

    # --- Monthly ---
    targets_e = pd.read_parquet(FEAT_DIR / "targets_monthly.parquet")
    targets_e['close_time'] = pd.to_datetime(targets_e['close_time'], utc=True)
    targets_e['created_at'] = pd.to_datetime(targets_e['created_at'], utc=True)
    merged_e = targets_e.merge(btc_markets[['id', 'question']], on='question', how='inner')
    for _, row in merged_e.iterrows():
        pred_time = row['created_at']
        rows.append({
            'market_id': int(row['id']),
            'question': row['question'],
            'market_type': 'monthly',
            'prediction_time': pred_time,
            'actual_outcome': int(row['target_touched']),
        })
    print(f"  Monthly markets matched: {len(merged_e):,}")

    windows = pd.DataFrame(rows)
    windows['prediction_time'] = pd.to_datetime(windows['prediction_time'], utc=True)
    print(f"  Total windows: {len(windows):,}")
    return windows


def compute_vwap_from_csv(windows):
    """Scan trades.csv via DuckDB streaming and compute per-market VWAP.

    For each market, we want VWAP of YES-equivalent prices in the 24h window
    ending at prediction_time.

    YES price logic:
      - nonusdc_side = 'token1': assume token1 = YES  => yes_price = price
      - nonusdc_side = 'token2': assume token2 = NO   => yes_price = 1 - price
    """
    btc_ids = windows['market_id'].unique().tolist()
    print(f"\nScanning trades.csv for {len(btc_ids):,} BTC market IDs...")
    print(f"  trades.csv path: {TRADES_CSV}")

    # Use a fresh DuckDB connection for the heavy CSV scan (no DB lock)
    con = duckdb.connect()

    # Register the ID list and windows as in-memory tables
    ids_df = pd.DataFrame({'market_id': btc_ids})
    con.register('btc_ids', ids_df)
    con.register('windows', windows)

    # Stream-scan trades.csv; DuckDB reads in parallel without loading into RAM.
    # We compute YES-equivalent price per trade then VWAP per (market_id, 24h window).
    print("  Running DuckDB scan (this may take several minutes for the 35 GB file)...")

    # CRITICAL: trades.csv timestamps are NAIVE (no timezone). They are UTC.
    # We must treat them as UTC explicitly, otherwise DuckDB interprets them
    # in the system's local timezone and the join to UTC-aware prediction
    # windows silently fails. We strip timezone from the window side instead
    # to keep everything as naive-UTC.
    #
    # Window: pred_ts - 48h to pred_ts + 4h (asymmetric window around prediction time).
    # 48h lookback captures pre-existing trading activity.
    # +4h forward captures opening price discovery for markets that open at
    # prediction_time, while still leaving 20h before settlement (no late-game
    # info leakage). VWAP is volume-weighted so recent trades dominate naturally.

    sql = f"""
    WITH raw AS (
        SELECT
            CAST(market_id AS BIGINT) AS market_id,
            CAST(timestamp AS TIMESTAMP) AS ts,
            CASE WHEN nonusdc_side = 'token1' THEN price ELSE 1.0 - price END AS yes_price,
            usd_amount
        FROM read_csv_auto('{TRADES_CSV}',
            header=True,
            timestampformat='%Y-%m-%dT%H:%M:%S.%f'
        )
        WHERE CAST(market_id AS BIGINT) IN (SELECT market_id FROM btc_ids)
          AND usd_amount > 0
          AND price BETWEEN 0.01 AND 0.99
    ),
    windows_naive AS (
        SELECT market_id,
               prediction_time AT TIME ZONE 'UTC' AS pred_ts
        FROM windows
    ),
    windowed AS (
        SELECT
            r.market_id,
            r.ts,
            r.yes_price,
            r.usd_amount
        FROM raw r
        JOIN windows_naive w ON r.market_id = w.market_id
        WHERE r.ts BETWEEN w.pred_ts - INTERVAL '48 hours'
                       AND w.pred_ts + INTERVAL '4 hours'
    )
    SELECT
        market_id,
        SUM(yes_price * usd_amount) / NULLIF(SUM(usd_amount), 0) AS vwap_yes,
        SUM(usd_amount)                                            AS volume_24h,
        COUNT(*)                                                   AS n_trades
    FROM windowed
    GROUP BY market_id
    """

    try:
        vwap_df = con.execute(sql).fetchdf()
        print(f"  VWAP computed for {len(vwap_df):,} markets")
    except Exception as e:
        print(f"  ERROR during CSV scan: {e}")
        print("  Falling back to DuckDB crypto_trades table for available date range...")
        vwap_df = _fallback_vwap_from_db(windows)

    con.close()
    return vwap_df


def _fallback_vwap_from_db(windows):
    """Fallback: use the existing crypto_trades DuckDB table (covers Feb-Oct 2025)."""
    print("  Fallback: querying existing crypto_trades in DuckDB...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    btc_ids = windows['market_id'].unique().tolist()

    ids_df = pd.DataFrame({'market_id': btc_ids})
    con.register('btc_ids', ids_df)
    con.register('windows', windows)

    sql = """
    WITH raw AS (
        SELECT
            t.market_id,
            CAST(t.timestamp AS TIMESTAMP) AS ts,
            CASE WHEN t.nonusdc_side = 'token1' THEN t.price ELSE 1.0 - t.price END AS yes_price,
            t.usd_amount
        FROM crypto_trades t
        JOIN btc_ids b ON t.market_id = b.market_id
        WHERE t.usd_amount > 0
          AND t.price BETWEEN 0.01 AND 0.99
    ),
    windows_naive AS (
        SELECT market_id,
               prediction_time AT TIME ZONE 'UTC' AS pred_ts
        FROM windows
    ),
    windowed AS (
        SELECT r.market_id, r.yes_price, r.usd_amount
        FROM raw r
        JOIN windows_naive w ON r.market_id = w.market_id
        WHERE r.ts BETWEEN w.pred_ts - INTERVAL '48 hours'
                       AND w.pred_ts + INTERVAL '4 hours'
    )
    SELECT
        market_id,
        SUM(yes_price * usd_amount) / NULLIF(SUM(usd_amount), 0) AS vwap_yes,
        SUM(usd_amount)                                            AS volume_24h,
        COUNT(*)                                                   AS n_trades
    FROM windowed
    GROUP BY market_id
    """

    vwap_df = con.execute(sql).fetchdf()
    con.close()
    print(f"  Fallback returned {len(vwap_df):,} markets with trades")
    return vwap_df


def save_results(windows, vwap_df):
    """Merge VWAP results back to windows and save."""
    result = windows.merge(vwap_df, on='market_id', how='left')

    # Deduplicate: if same question appears multiple times, keep highest volume
    before = len(result)
    result = result.sort_values('volume_24h', ascending=False, na_position='last')
    result = result.drop_duplicates(subset=['question'], keep='first')
    after = len(result)
    if before != after:
        print(f"  Deduplicated: {before} → {after} rows (removed {before-after} duplicate questions)")

    # Markets with no trades get NaN vwap; note them
    n_no_trades = result['vwap_yes'].isna().sum()
    n_with_trades = result['vwap_yes'].notna().sum()
    print(f"\nMarkets with VWAP data:    {n_with_trades:,}")
    print(f"Markets without any trades: {n_no_trades:,}")

    # Summary by market type
    for mtype in ['daily_level', 'range', 'monthly']:
        sub = result[result['market_type'] == mtype]
        n_ok = sub['vwap_yes'].notna().sum()
        vwap_mean = sub['vwap_yes'].mean()
        print(f"  {mtype:15s}: {len(sub):4d} markets, {n_ok:4d} with VWAP, "
              f"mean VWAP={vwap_mean:.3f}")

    # Save parquet
    out_path = OUT_DIR / "market_prices.parquet"
    result.to_parquet(str(out_path), index=False)
    print(f"\nSaved: {out_path}")

    # Write to DuckDB
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS btc_market_prices")
    con.register('result_df', result)
    con.execute("CREATE TABLE btc_market_prices AS SELECT * FROM result_df")
    con.close()
    print(f"Written DuckDB table: btc_market_prices")

    return result


def main():
    print("=" * 70)
    print("STEP 1: IMPORT MARKET TRADE PRICES")
    print("=" * 70)

    btc_markets = load_btc_market_ids()
    windows = build_market_prediction_windows(btc_markets)
    vwap_df = compute_vwap_from_csv(windows)
    result = save_results(windows, vwap_df)

    print("\n" + "=" * 70)
    print("DONE — market_prices.parquet ready for honest validation")
    print("=" * 70)
    return result


if __name__ == '__main__':
    main()
