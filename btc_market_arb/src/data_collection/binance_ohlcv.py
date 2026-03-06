"""
binance_ohlcv.py — Binance OHLCV Data Collection
==================================================

Collects historical OHLCV (Open, High, Low, Close, Volume) candlestick
data from Binance's public REST API. No API key required.

Timeframes collected:
    - 15m, 1h, 4h, 1d  (default)
    - 1m, 5m  (skipped by default — set env BINANCE_COLLECT_INTRADAY=1)

FIXES (2026-02-07):
    - Exponential backoff retry for 503/429/502/504 errors
    - Checkpoint resume: saves progress every 500 requests, can restart
    - Skip 1m/5m by default (1m = ~260GB, not needed for initial pipeline)
    - IP ban detection (HTTP 418) with 120s cooldown
    - Progress logging every 50 requests
"""

import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

BINANCE_BASE = "https://api.binance.com"
MAX_CANDLES = 1000
RATE_LIMIT_S = 0.12  # ~8 req/s, well under Binance limits


# ── Retry helper ─────────────────────────────────────────────────────────

def _retry_request(url, params=None, max_retries=5, timeout=15):
    """GET with exponential backoff for transient errors."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            elif resp.status_code == 418:
                # Binance IP ban — wait longer
                logger.warning("Binance IP ban (418), waiting 120s...")
                time.sleep(120)
                continue
            elif resp.status_code in (429, 503, 502, 504):
                wait = min(2 ** attempt * 3, 60)
                logger.warning(
                    f"HTTP {resp.status_code} attempt {attempt+1}/{max_retries}, "
                    f"retry in {wait}s..."
                )
                time.sleep(wait)
                continue
            else:
                resp.raise_for_status()
        except requests.exceptions.Timeout:
            wait = min(2 ** attempt * 3, 60)
            logger.warning(f"Timeout attempt {attempt+1}, retry in {wait}s...")
            time.sleep(wait)
        except requests.exceptions.ConnectionError:
            wait = min(2 ** attempt * 2, 30)
            logger.warning(f"Connection error attempt {attempt+1}, retry in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} retries: {url}")


# ── Fetch candles ─────────────────────────────────────────────────────────

def fetch_klines(symbol, interval, start_time, end_time=None, limit=MAX_CANDLES):
    """Fetch candles from Binance with retry logic."""
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_time,
        "limit": limit,
    }
    if end_time:
        params["endTime"] = end_time

    resp = _retry_request(
        f"{BINANCE_BASE}/api/v3/klines",
        params=params,
        max_retries=5,
        timeout=15,
    )
    return resp.json()


# ── Checkpoint helpers ────────────────────────────────────────────────────

def _save_checkpoint(candles_df, out_file, checkpoint_file):
    """Save progress to parquet + JSON checkpoint."""
    candles_df.to_parquet(out_file, engine="pyarrow", index=False)
    last_ts = int(candles_df["timestamp"].iloc[-1].timestamp() * 1000)
    with open(checkpoint_file, "w") as f:
        json.dump({"last_ts": last_ts, "count": len(candles_df)}, f)
    logger.info(f"  Checkpoint: {len(candles_df):,} candles saved")


# ── Collect single timeframe ──────────────────────────────────────────────

def collect_binance_ohlcv(
    symbol: str = "BTCUSDT",
    interval: str = "4h",
    start_date: str = "2017-08-17",
    output_dir: str = "data/raw/binance",
) -> pd.DataFrame:
    """
    Collect OHLCV data for a single symbol/timeframe with:
    - Retry logic for transient errors
    - Checkpoint resume (saves every 500 requests)
    - Progress logging
    """
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / f"{symbol.lower()}_{interval}.parquet"
    checkpoint_file = Path(output_dir) / f".checkpoint_{symbol.lower()}_{interval}.json"

    start_ts = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ts = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)

    # Resume from checkpoint if exists
    existing_candles = []
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            ckpt = json.load(f)
        start_ts = ckpt["last_ts"] + 1
        if out_file.exists():
            df_existing = pd.read_parquet(out_file)
            existing_candles = df_existing.values.tolist()
        logger.info(f"Resuming {interval} from checkpoint ({ckpt.get('count', '?')} candles)")

    # Estimate total requests for progress
    interval_ms_map = {
        "1m": 60000, "5m": 300000, "15m": 900000,
        "1h": 3600000, "4h": 14400000, "1d": 86400000,
    }
    interval_ms = interval_ms_map.get(interval, 3600000)
    total_candles_est = (end_ts - start_ts) / interval_ms
    total_requests_est = max(1, int(total_candles_est / MAX_CANDLES))

    logger.info(
        f"Collecting {symbol} {interval} from {pd.Timestamp(start_ts, unit='ms')} "
        f"(~{total_candles_est:,.0f} candles, ~{total_requests_est} requests)"
    )

    new_candles = []
    current_ts = start_ts
    request_count = 0

    while current_ts < end_ts:
        try:
            raw = fetch_klines(
                symbol=symbol,
                interval=interval,
                start_time=current_ts,
                limit=MAX_CANDLES,
            )

            if not raw:
                break

            for row in raw:
                new_candles.append([
                    pd.Timestamp(row[0], unit="ms", tz="UTC"),
                    float(row[1]),  # open
                    float(row[2]),  # high
                    float(row[3]),  # low
                    float(row[4]),  # close
                    float(row[5]),  # volume
                ])

            current_ts = raw[-1][0] + 1
            request_count += 1

            # Progress logging
            if request_count % 50 == 0:
                pct = min(100, request_count / max(1, total_requests_est) * 100)
                latest = pd.Timestamp(raw[-1][0], unit="ms")
                logger.info(
                    f"  {symbol} {interval}: {len(new_candles):,} new candles "
                    f"({pct:.0f}%), latest: {latest}"
                )

            # Checkpoint every 500 requests
            if request_count % 500 == 0:
                df_ckpt = pd.DataFrame(
                    existing_candles + new_candles,
                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                )
                df_ckpt = df_ckpt.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
                _save_checkpoint(df_ckpt, out_file, checkpoint_file)

            time.sleep(RATE_LIMIT_S)

        except Exception as e:
            logger.error(f"Error collecting {symbol} {interval}: {e}")
            # Save checkpoint before re-raising
            if new_candles:
                df_ckpt = pd.DataFrame(
                    existing_candles + new_candles,
                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                )
                df_ckpt = df_ckpt.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
                _save_checkpoint(df_ckpt, out_file, checkpoint_file)
            raise

    # Final save
    all_candles = existing_candles + new_candles
    if all_candles:
        df = pd.DataFrame(
            all_candles,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(f"Saved {len(df):,} {interval} candles → {out_file}")

        # Clean up checkpoint
        if checkpoint_file.exists():
            checkpoint_file.unlink()

        return df

    return pd.DataFrame()


# ── Main entry point (called by collect_all.py) ─────────────────────────

def collect_all_binance_data(cfg: dict) -> dict:
    """
    Main entry point called by collect_all.py.

    Collects OHLCV for BTC (and optionally ETH) across multiple timeframes.
    Skips 1m/5m by default (too large). Set env BINANCE_COLLECT_INTRADAY=1
    to include them.
    """
    binance_cfg = cfg.get("data_collection", {}).get("binance", {})
    output_dir = os.path.join(
        cfg.get("paths", {}).get("data_raw", "data/raw"), "binance"
    )

    results = {}

    # --- BTC timeframes ---
    btc_timeframes = binance_cfg.get("btc_timeframes", ["15m", "1h", "4h", "1d"])
    symbol = binance_cfg.get("symbol_btc", "BTCUSDT")
    start_dates = binance_cfg.get("start_dates", {})

    # Skip 1m and 5m unless explicitly requested
    collect_intraday = os.environ.get("BINANCE_COLLECT_INTRADAY", "0") == "1"
    if not collect_intraday:
        skip_tf = {"1m", "5m"}
        skipped = [tf for tf in btc_timeframes if tf in skip_tf]
        if skipped:
            logger.info(
                f"Skipping {', '.join(skipped)} (very large). "
                f"Set BINANCE_COLLECT_INTRADAY=1 to include."
            )
        btc_timeframes = [tf for tf in btc_timeframes if tf not in skip_tf]

    for tf in btc_timeframes:
        start = start_dates.get(tf, "2017-08-17")
        try:
            df = collect_binance_ohlcv(
                symbol=symbol, interval=tf,
                start_date=start, output_dir=output_dir,
            )
            results[f"{symbol}_{tf}"] = len(df) if not df.empty else 0
        except Exception as e:
            logger.error(f"Failed {symbol} {tf}: {e}")
            results[f"{symbol}_{tf}"] = f"FAILED: {e}"

    # --- ETH timeframes ---
    eth_timeframes = binance_cfg.get("eth_timeframes", ["4h", "1d"])
    eth_symbol = binance_cfg.get("symbol_eth", "ETHUSDT")

    for tf in eth_timeframes:
        start = start_dates.get(tf, "2017-08-17")
        try:
            df = collect_binance_ohlcv(
                symbol=eth_symbol, interval=tf,
                start_date=start, output_dir=output_dir,
            )
            results[f"{eth_symbol}_{tf}"] = len(df) if not df.empty else 0
        except Exception as e:
            logger.error(f"Failed {eth_symbol} {tf}: {e}")
            results[f"{eth_symbol}_{tf}"] = f"FAILED: {e}"

    return results