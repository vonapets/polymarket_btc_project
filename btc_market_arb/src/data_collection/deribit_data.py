"""
deribit_data.py — Deribit Options Data Collection
===================================================

Collects two categories of data from Deribit:

1. **DVOL Index** (historical): Daily BTC implied volatility index, analogous
   to VIX. Primary source: Deribit public API. Fallback: CryptoDataDownload.
   Used as a feature and benchmark for implied vol.

2. **Options Chain Snapshots** (live/daily): Full BTC option chain with
   strike prices, expiration dates, bid/ask, implied volatility, and Greeks.
   Collected via Deribit's public REST API (no auth required for market data).

API Reference:
    https://docs.deribit.com/#public-get_instruments
    https://docs.deribit.com/#public-get_order_book
    https://docs.deribit.com/#public-get_book_summary_by_currency

FIXES v2 (2026-02-07):
    - Correct CryptoDataDownload URL: DeriBit_volatility_OHLC_BTC.csv
    - Chunk Deribit API into 90-day windows (avoids 400 Bad Request)
    - Retry with backoff for transient errors
"""

import os
import io
import time
import json
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

DERIBIT_BASE = "https://www.deribit.com/api/v2"

# CORRECT CDD URL (confirmed by fetching the actual page)
DVOL_URL_PRIMARY = "https://www.cryptodatadownload.com/cdd/DeriBit_volatility_OHLC_BTC.csv"


# ── Retry helper ─────────────────────────────────────────────────────────

def _request_with_retry(url, params=None, max_retries=3, timeout=30):
    """GET with exponential backoff for transient errors."""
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
            elif resp.status_code == 400:
                # Bad request — don't retry, return response for caller to handle
                return resp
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


# ── DVOL via Deribit API (preferred, no third-party dependency) ──────────

def fetch_dvol_from_api(
    start_date: str = "2021-03-01",
    resolution: int = 86400,  # 1 day in ms
) -> pd.DataFrame:
    """
    Fetch DVOL index history directly from Deribit public API.

    Uses /public/get_volatility_index_data endpoint.
    Chunks into 90-day windows to avoid 400 Bad Request errors.

    Parameters
    ----------
    start_date : str
        Start date (YYYY-MM-DD). DVOL available from ~March 2021.
    resolution : int
        Candle resolution in milliseconds. 86400000 = 1 day.

    Returns
    -------
    pd.DataFrame
        Columns: date, dvol_open, dvol_high, dvol_low, dvol_close
    """
    start_ts = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ts = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)

    # Chunk size: 90 days in milliseconds
    # Deribit returns 400 if the range is too large
    chunk_ms = 90 * 24 * 3600 * 1000

    all_data = []
    current_start = start_ts
    chunk_count = 0

    logger.info("Fetching DVOL from Deribit API...")

    while current_start < end_ts:
        current_end = min(current_start + chunk_ms, end_ts)

        params = {
            "currency": "BTC",
            "start_timestamp": current_start,
            "end_timestamp": current_end,
            "resolution": str(resolution),
        }

        try:
            resp = _request_with_retry(
                f"{DERIBIT_BASE}/public/get_volatility_index_data",
                params=params,
                max_retries=3,
                timeout=15,
            )
            if resp.status_code != 200:
                logger.warning(f"Deribit API returned {resp.status_code} for chunk, skipping")
                current_start = current_end + 1
                time.sleep(0.5)
                continue
            data = resp.json()

            result = data.get("result", {})
            candles = result.get("data", [])

            if candles:
                all_data.extend(candles)
                chunk_count += 1

            # Move to next chunk
            current_start = current_end + 1
            time.sleep(0.2)

        except Exception as e:
            logger.warning(f"Deribit API DVOL fetch error: {e}")
            # Skip this chunk and try the next
            current_start = current_end + 1
            time.sleep(1)

    if not all_data:
        logger.warning("Deribit API returned no DVOL data")
        return pd.DataFrame()

    df = pd.DataFrame(all_data, columns=["timestamp_ms", "dvol_open", "dvol_high", "dvol_low", "dvol_close"])
    df["date"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df[["date", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]]
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    for col in ["dvol_open", "dvol_high", "dvol_low", "dvol_close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info(
        f"Fetched {len(df)} DVOL records from Deribit API in {chunk_count} chunks "
        f"({df['date'].min()} to {df['date'].max()})"
    )
    return df


# ── DVOL via CryptoDataDownload (fallback) ────────────────────────────────

def fetch_dvol_from_cdd() -> pd.DataFrame:
    """
    Download historical BTC DVOL index from CryptoDataDownload.
    The correct URL is DeriBit_volatility_OHLC_BTC.csv (confirmed 2026-02-07).
    """
    urls = [
        DVOL_URL_PRIMARY,
        # Legacy URLs (in case they revert)
        "https://www.cryptodatadownload.com/cdd/Deribit_BTCDVOL_d.csv",
        "https://www.cryptodatadownload.com/cdd/Deribit_BTCDVOL_1d.csv",
        "https://www.cryptodatadownload.com/cdd/Deribit_DVOL_BTC_d.csv",
    ]

    for url in urls:
        logger.info(f"Trying DVOL download from {url}...")
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                text = resp.text

                # CDD files have a header comment line
                lines = text.strip().split("\n")
                if "cryptodatadownload" in lines[0].lower():
                    lines = lines[1:]

                csv_text = "\n".join(lines)
                df = pd.read_csv(io.StringIO(csv_text))

                df.columns = df.columns.str.strip().str.lower()

                rename_map = {}
                for col in df.columns:
                    if col == "date":
                        continue
                    elif col == "open":
                        rename_map[col] = "dvol_open"
                    elif col == "high":
                        rename_map[col] = "dvol_high"
                    elif col == "low":
                        rename_map[col] = "dvol_low"
                    elif col == "close":
                        rename_map[col] = "dvol_close"

                df = df.rename(columns=rename_map)

                keep_cols = ["date", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]
                df = df[[c for c in keep_cols if c in df.columns]]

                df["date"] = pd.to_datetime(df["date"], utc=True)
                for col in ["dvol_open", "dvol_high", "dvol_low", "dvol_close"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")

                df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
                logger.info(f"Downloaded {len(df)} DVOL records from CDD ({df['date'].min()} to {df['date'].max()})")
                return df

            else:
                logger.warning(f"Failed to download from {url}: {resp.status_code} {resp.reason}")
        except Exception as e:
            logger.warning(f"Failed to download from {url}: {e}")

    logger.warning("CryptoDataDownload failed, trying local CSV...")
    return pd.DataFrame()


# ── Load existing CSV ─────────────────────────────────────────────────────

def load_existing_dvol_csv(csv_path: str) -> pd.DataFrame:
    """
    Load existing DVOL CSV (e.g., deribit_dvol_btc.csv from project root).
    Handles the CryptoDataDownload header comment line.
    """
    if not os.path.exists(csv_path):
        return pd.DataFrame()

    logger.info(f"Loading existing DVOL CSV from {csv_path}")

    # Read and detect header line
    with open(csv_path) as f:
        lines = f.readlines()

    header_idx = 0
    for i, line in enumerate(lines):
        if "date" in line.lower() and "open" in line.lower():
            header_idx = i
            break

    csv_text = "".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(csv_text))

    df.columns = df.columns.str.strip().str.lower()

    rename_map = {}
    for col in df.columns:
        if col == "date":
            continue
        elif col == "open":
            rename_map[col] = "dvol_open"
        elif col == "high":
            rename_map[col] = "dvol_high"
        elif col == "low":
            rename_map[col] = "dvol_low"
        elif col == "close":
            rename_map[col] = "dvol_close"

    df = df.rename(columns=rename_map)

    keep_cols = ["date", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]
    df = df[[c for c in keep_cols if c in df.columns]]

    df["date"] = pd.to_datetime(df["date"], utc=True)
    for col in ["dvol_open", "dvol_high", "dvol_low", "dvol_close"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} DVOL records from local CSV")
    return df


def collect_dvol(
    output_dir: str = "data/raw/deribit",
    existing_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Collect DVOL data using a waterfall of sources:
    1. Deribit public API (most reliable)
    2. CryptoDataDownload (fallback)
    3. Existing local CSV file (last resort)

    All sources are merged to get maximum coverage.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = Path(output_dir) / "btc_dvol_daily.parquet"

    frames = []

    # Source 1: Deribit API
    df_api = fetch_dvol_from_api()
    if not df_api.empty:
        frames.append(df_api)

    # Source 2: CryptoDataDownload
    df_cdd = fetch_dvol_from_cdd()
    if not df_cdd.empty:
        frames.append(df_cdd)

    # Source 3: existing CSV files in common locations
    csv_candidates = [
        existing_csv,
        "deribit_dvol_btc.csv",
        "data/raw/deribit/deribit_dvol_btc.csv",
        "../deribit_dvol_btc.csv",
    ]
    for csv_path in csv_candidates:
        if csv_path and os.path.exists(csv_path):
            df_csv = load_existing_dvol_csv(csv_path)
            if not df_csv.empty:
                frames.append(df_csv)
                break

    if not frames:
        logger.error(
            "Could not collect DVOL data from any source. "
            "Place deribit_dvol_btc.csv in project root or data/raw/deribit/"
        )
        return pd.DataFrame()

    # Merge all sources, deduplicate by date, keep freshest data
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="first").reset_index(drop=True)

    df.to_parquet(filepath, engine="pyarrow", index=False)
    logger.info(f"Saved {len(df):,} DVOL records ({df['date'].min()} to {df['date'].max()}) to {filepath}")

    return df


# ── Options Chain Snapshot ────────────────────────────────────────────────

def get_btc_instruments(expired: bool = False) -> pd.DataFrame:
    """Fetch all BTC option instruments from Deribit."""
    params = {
        "currency": "BTC",
        "kind": "option",
        "expired": str(expired).lower(),
    }
    resp = _request_with_retry(
        f"{DERIBIT_BASE}/public/get_instruments", params=params, timeout=30
    )
    data = resp.json()

    if "result" not in data:
        logger.error(f"Unexpected API response: {data}")
        return pd.DataFrame()

    df = pd.DataFrame(data["result"])
    df["creation_date"] = pd.to_datetime(df["creation_timestamp"], unit="ms", utc=True)
    df["expiration_date"] = pd.to_datetime(df["expiration_timestamp"], unit="ms", utc=True)
    df["dte"] = (df["expiration_date"] - pd.Timestamp.now(tz=timezone.utc)).dt.total_seconds() / 86400

    return df


def get_book_summary(currency: str = "BTC") -> pd.DataFrame:
    """Fetch summary for ALL active BTC options."""
    resp = _request_with_retry(
        f"{DERIBIT_BASE}/public/get_book_summary_by_currency",
        params={"currency": currency, "kind": "option"},
        timeout=30,
    )
    data = resp.json()

    if "result" not in data:
        logger.error(f"Unexpected API response: {data}")
        return pd.DataFrame()

    df = pd.DataFrame(data["result"])
    df["creation_timestamp"] = pd.to_datetime(df["creation_timestamp"], unit="ms", utc=True)
    return df


def collect_options_snapshot(
    output_dir: str = "data/raw/deribit",
) -> Optional[pd.DataFrame]:
    """
    Collect a snapshot of all active BTC options.
    Merges instruments with book summaries.
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Fetching BTC option instruments...")
    instruments = get_btc_instruments()
    if instruments.empty:
        logger.warning("No instruments returned")
        return None

    logger.info(f"Found {len(instruments)} active BTC options")

    logger.info("Fetching book summary for all options...")
    books = get_book_summary()
    if books.empty:
        logger.warning("No book summaries returned")
        return None

    # Merge
    df = instruments.merge(
        books,
        on="instrument_name",
        how="inner",
        suffixes=("", "_book"),
    )

    # Save
    ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M")
    filepath = Path(output_dir) / f"btc_options_snapshot_{ts}.parquet"
    df.to_parquet(filepath, engine="pyarrow", index=False)
    logger.info(f"Saved {len(df)} option records to {filepath}")

    return df


# ── Main entry point ─────────────────────────────────────────────────────

def collect_all_deribit_data(cfg: dict) -> dict:
    """
    Main entry point called by collect_all.py.

    Parameters
    ----------
    cfg : dict
        Config dict (from config.yaml).
    """
    deribit_cfg = cfg.get("data_collection", {}).get("deribit", {})
    output_dir = os.path.join(cfg.get("paths", {}).get("data_raw", "data/raw"), "deribit")

    # Find existing CSV
    existing_csv = None
    for candidate in [
        "deribit_dvol_btc.csv",
        "data/raw/deribit/deribit_dvol_btc.csv",
    ]:
        if os.path.exists(candidate):
            existing_csv = candidate
            break

    results = {}

    # DVOL
    df_dvol = collect_dvol(output_dir=output_dir, existing_csv=existing_csv)
    results["dvol"] = len(df_dvol) if not df_dvol.empty else 0

    # Options snapshot
    try:
        df_opts = collect_options_snapshot(output_dir=output_dir)
        results["options"] = len(df_opts) if df_opts is not None else 0
    except Exception as e:
        logger.warning(f"Options snapshot failed (non-critical): {e}")
        results["options"] = 0

    return results