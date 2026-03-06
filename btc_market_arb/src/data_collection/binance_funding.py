"""
binance_funding.py — Binance Futures Funding Rate & Open Interest
==================================================================

Collects:
1. Perpetual funding rates (BTCUSDT) — 8-hourly since Sept 2019
2. Open interest history — daily aggregated

Both use public endpoints. No API key required.

FIXES (2026-02-07):
    - Graceful OI failure: the /futures/data/openInterestHist endpoint is
      geo-restricted from some regions even with VPN. OI is non-critical.
    - Retry logic with exponential backoff
    - Alternative OI endpoint: /futures/data/openInterestHist (public data API)
"""

import os
import time
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)

BINANCE_SPOT = "https://api.binance.com"
BINANCE_FAPI = "https://fapi.binance.com"
RATE_LIMIT_S = 0.15


def _retry_request(url, params=None, max_retries=3, timeout=15):
    """GET with exponential backoff."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            elif resp.status_code in (429, 503, 502, 504):
                wait = min(2 ** attempt * 2, 30)
                logger.warning(f"HTTP {resp.status_code} attempt {attempt+1}, retry in {wait}s")
                time.sleep(wait)
                continue
            elif resp.status_code == 418:
                logger.warning("IP ban (418), waiting 120s")
                time.sleep(120)
                continue
            elif resp.status_code == 400:
                # Geo-restriction or invalid params — don't retry
                error_data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                logger.warning(f"HTTP 400: {error_data.get('msg', resp.text[:200])}")
                return resp  # Return the 400 so caller can handle gracefully
            else:
                resp.raise_for_status()
        except requests.exceptions.Timeout:
            wait = min(2 ** attempt * 3, 30)
            logger.warning(f"Timeout attempt {attempt+1}, retry in {wait}s")
            time.sleep(wait)
        except requests.exceptions.ConnectionError:
            wait = min(2 ** attempt * 2, 30)
            logger.warning(f"Connection error attempt {attempt+1}, retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} retries: {url}")


# ── Funding Rates ─────────────────────────────────────────────────────────

def collect_funding_rates(
    symbol: str = "BTCUSDT",
    start_date: str = "2019-09-10",
    output_dir: str = "data/raw/binance",
) -> pd.DataFrame:
    """
    Collect perpetual funding rates from Binance futures.
    Uses /fapi/v1/fundingRate (public, 1000 records per request).
    """
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / f"{symbol.lower()}_funding_rates.parquet"

    start_ts = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ts = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)

    all_records = []
    current_ts = start_ts

    logger.info(f"Collecting {symbol} funding rates from {start_date}...")

    while current_ts < end_ts:
        try:
            resp = _retry_request(
                f"{BINANCE_FAPI}/fapi/v1/fundingRate",
                params={
                    "symbol": symbol,
                    "startTime": current_ts,
                    "limit": 1000,
                },
                max_retries=3,
                timeout=15,
            )

            if resp.status_code != 200:
                logger.warning(f"Funding rate request failed: HTTP {resp.status_code}")
                break

            data = resp.json()
            if not data:
                break

            for row in data:
                all_records.append({
                    "timestamp": pd.Timestamp(row["fundingTime"], unit="ms", tz="UTC"),
                    "funding_rate": float(row["fundingRate"]),
                    "mark_price": float(row.get("markPrice", 0)),
                })

            current_ts = data[-1]["fundingTime"] + 1
            time.sleep(RATE_LIMIT_S)

        except Exception as e:
            logger.error(f"Funding rate collection error: {e}")
            break

    if all_records:
        df = pd.DataFrame(all_records)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(f"Saved {len(df):,} funding rate records → {out_file}")
        return df

    logger.warning("No funding rate data collected")
    return pd.DataFrame()


# ── Open Interest ─────────────────────────────────────────────────────────

def collect_open_interest(
    symbol: str = "BTCUSDT",
    start_date: str = "2020-01-01",
    output_dir: str = "data/raw/binance",
) -> pd.DataFrame:
    """
    Collect open interest history from Binance public data API.

    Uses /futures/data/openInterestHist endpoint (public, no auth).
    This endpoint has a 30-day lookback limit per request.

    NOTE: This endpoint is GEO-RESTRICTED from some regions.
    If it fails, OI data is skipped — it's non-critical for the model.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / f"{symbol.lower()}_open_interest_1d.parquet"

    start_ts = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ts = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)

    all_records = []
    current_ts = start_ts

    # 30-day chunks (endpoint limitation)
    chunk_ms = 30 * 24 * 3600 * 1000

    logger.info(f"Collecting {symbol} open interest from {start_date}...")

    while current_ts < end_ts:
        chunk_end = min(current_ts + chunk_ms, end_ts)
        try:
            resp = _retry_request(
                f"{BINANCE_FAPI}/futures/data/openInterestHist",
                params={
                    "symbol": symbol,
                    "period": "1d",
                    "startTime": current_ts,
                    "endTime": chunk_end,
                    "limit": 500,
                },
                max_retries=2,
                timeout=15,
            )

            if resp.status_code == 400:
                # Geo-restricted or invalid params
                logger.warning(
                    "OI endpoint returned 400 (likely geo-restricted). "
                    "Skipping OI collection — this is non-critical."
                )
                break

            if resp.status_code != 200:
                logger.warning(f"OI request failed: HTTP {resp.status_code}")
                current_ts = chunk_end + 1
                continue

            data = resp.json()
            if isinstance(data, list) and data:
                for row in data:
                    all_records.append({
                        "timestamp": pd.Timestamp(row["timestamp"], unit="ms", tz="UTC"),
                        "open_interest": float(row["sumOpenInterest"]),
                        "open_interest_value": float(row["sumOpenInterestValue"]),
                    })
                current_ts = data[-1]["timestamp"] + 1
            else:
                current_ts = chunk_end + 1

            time.sleep(RATE_LIMIT_S)

        except Exception as e:
            logger.warning(f"OI collection error: {e}")
            current_ts = chunk_end + 1

    if all_records:
        df = pd.DataFrame(all_records)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(f"Saved {len(df):,} OI records → {out_file}")
        return df

    logger.warning("No OI data collected (endpoint may be geo-restricted)")
    return pd.DataFrame()


# ── Main entry point (called by collect_all.py) ─────────────────────────

def collect_all_funding_data(cfg: dict) -> dict:
    """
    Main entry point called by collect_all.py.
    Collects funding rates + open interest.
    """
    futures_cfg = cfg.get("data_collection", {}).get("binance_futures", {})
    output_dir = os.path.join(
        cfg.get("paths", {}).get("data_raw", "data/raw"), "binance"
    )

    results = {}

    # Funding rates (reliable)
    df_funding = collect_funding_rates(
        start_date=futures_cfg.get("funding_start", "2019-09-10"),
        output_dir=output_dir,
    )
    results["funding_rates"] = len(df_funding) if not df_funding.empty else 0

    # Open interest (may fail if geo-restricted)
    df_oi = collect_open_interest(
        start_date=futures_cfg.get("oi_start", "2020-01-01"),
        output_dir=output_dir,
    )
    results["open_interest"] = len(df_oi) if not df_oi.empty else 0

    return results