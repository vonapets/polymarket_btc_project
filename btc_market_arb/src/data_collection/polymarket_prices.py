"""
polymarket_prices.py — Polymarket Bracket Price History
========================================================

Collects historical price data for BTC bracket markets.

Two data sources:
1. CLOB API prices-history — granular price time series
2. Gamma API markets — resolution data, final prices, volume

KNOWN ISSUE (as of late 2025):
    Polymarket's CLOB prices-history endpoint returns EMPTY for most
    resolved markets, especially at fidelity < 720 (12h). This is a
    confirmed bug (GitHub issues #189, #216).

    For backtesting, we need:
    - Entry/exit prices → Gamma API provides these
    - Resolution outcomes → Gamma API provides these
    - Full price history → CLOB works for ACTIVE markets only

    Strategy: Try CLOB first (test with small sample), fall back to
    Gamma API which provides sufficient data for backtesting.

FIXES (2026-02-07):
    - Changed fidelity from 60 → 720 (minimum for resolved markets)
    - Use startTs/endTs instead of interval=max
    - Add Gamma API fallback for market resolution + pricing data
    - Token IDs handled as strings (not float64) to prevent precision loss
"""

import os
import time
import logging
import shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, List

import requests
import pandas as pd

logger = logging.getLogger(__name__)

CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"
RATE_LIMIT_S = 0.3  # Be gentle with Polymarket


# ── CLOB price history ────────────────────────────────────────────────────

def fetch_token_price_history(
    token_id: str,
    start_ts: int,
    end_ts: int,
    fidelity: int = 720,
) -> list:
    """
    Fetch price history for a single token from CLOB API.

    Parameters
    ----------
    token_id : str
        The full token ID string (NOT float — precision matters!)
    start_ts : int
        Unix timestamp (seconds) for start
    end_ts : int
        Unix timestamp (seconds) for end
    fidelity : int
        Minutes per data point. 720 (12h) is minimum for resolved markets.

    Returns
    -------
    list of dicts with {t: timestamp, p: price}
    """
    try:
        resp = requests.get(
            f"{CLOB_BASE}/prices-history",
            params={
                "market": token_id,
                "startTs": start_ts,
                "endTs": end_ts,
                "fidelity": fidelity,
            },
            timeout=15,
        )

        if resp.status_code == 200:
            data = resp.json()
            return data.get("history", [])
        else:
            return []

    except Exception as e:
        logger.debug(f"CLOB price fetch error for {token_id[:30]}...: {e}")
        return []


def test_clob_availability(df_markets: pd.DataFrame, sample_size: int = 10) -> bool:
    """
    Test if CLOB prices-history is returning data.
    Returns True if the endpoint is working for resolved markets.
    """
    logger.info(f"Testing CLOB price history with {sample_size} tokens...")

    sample = df_markets.head(sample_size)
    success = 0
    total = 0

    for _, row in sample.iterrows():
        # Use token1 (YES token)
        token_id = str(row.get("token1", ""))
        if not token_id or token_id == "nan":
            continue

        created = pd.Timestamp(row.get("createdAt", "2024-01-01"))
        start_ts = int(created.timestamp())
        end_ts = int((created + timedelta(days=2)).timestamp())

        history = fetch_token_price_history(token_id, start_ts, end_ts, fidelity=720)
        total += 1

        if history:
            success += 1
            logger.info(f"  ✓ Token {token_id[:20]}... → {len(history)} price points")
        else:
            logger.debug(f"  ✗ Token {token_id[:20]}... → empty")

        time.sleep(RATE_LIMIT_S)

    logger.info(f"CLOB test: {success}/{total} returned data")
    return success > 0


def collect_clob_prices(
    df_markets: pd.DataFrame,
    output_dir: str,
) -> pd.DataFrame:
    """
    Collect price histories from CLOB for all bracket tokens.
    Uses fidelity=720 (12h minimum for resolved markets).
    """
    all_prices = []

    unique_markets = df_markets.drop_duplicates(subset=["condition_id"])
    logger.info(f"Fetching CLOB prices for {len(unique_markets)} unique markets...")

    for idx, (_, row) in enumerate(unique_markets.iterrows()):
        created = pd.Timestamp(row.get("createdAt", "2024-01-01"))
        closed = pd.Timestamp(row.get("closedTime", created + timedelta(days=2)))

        start_ts = int(created.timestamp())
        end_ts = int(closed.timestamp()) + 86400  # +1 day buffer

        for token_col in ["token1", "token2"]:
            token_id = str(row.get(token_col, ""))
            if not token_id or token_id == "nan":
                continue

            history = fetch_token_price_history(token_id, start_ts, end_ts, fidelity=720)

            if history:
                for point in history:
                    all_prices.append({
                        "condition_id": row.get("condition_id"),
                        "token_id": token_id,
                        "token_type": "YES" if token_col == "token1" else "NO",
                        "timestamp": pd.Timestamp(point["t"], unit="s", tz="UTC"),
                        "price": float(point["p"]),
                        "market_slug": row.get("market_slug", ""),
                        "bracket_range": row.get("bracket_range", ""),
                    })

            time.sleep(RATE_LIMIT_S)

        if (idx + 1) % 50 == 0:
            logger.info(f"  Processed {idx+1}/{len(unique_markets)} markets, {len(all_prices)} price points")

    if all_prices:
        df = pd.DataFrame(all_prices)
        out_file = Path(output_dir) / "clob_price_history.parquet"
        df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(f"Saved {len(df):,} CLOB price records → {out_file}")
        return df

    logger.warning("No CLOB price data collected")
    return pd.DataFrame()


# ── Gamma API fallback ────────────────────────────────────────────────────

def collect_gamma_market_data(
    df_markets: pd.DataFrame,
    output_dir: str,
) -> pd.DataFrame:
    """
    Use Gamma API to get market resolution data and last trade prices.
    This gives us what we actually need for backtesting:
    - Market prices at time of entry (outcomePrices)
    - Resolution outcomes (which bracket won)
    - Volume and liquidity data
    """
    os.makedirs(output_dir, exist_ok=True)

    all_market_data = []
    unique_slugs = df_markets["market_slug"].dropna().unique()
    logger.info(f"Fetching Gamma data for {len(unique_slugs)} unique market slugs...")

    batch_size = 50
    for i in range(0, len(unique_slugs), batch_size):
        batch = unique_slugs[i:i + batch_size]

        for slug in batch:
            try:
                resp = requests.get(
                    f"{GAMMA_BASE}/markets",
                    params={"slug": slug},
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip, deflate",  # NO brotli
                    },
                    timeout=15,
                )

                if resp.status_code == 200:
                    markets = resp.json()
                    if isinstance(markets, list):
                        for m in markets:
                            outcome_prices = m.get("outcomePrices")
                            all_market_data.append({
                                "slug": slug,
                                "condition_id": m.get("conditionId"),
                                "question": m.get("question"),
                                "outcome_yes_price": outcome_prices[0] if outcome_prices and len(outcome_prices) > 0 else None,
                                "outcome_no_price": outcome_prices[1] if outcome_prices and len(outcome_prices) > 1 else None,
                                "volume": m.get("volume"),
                                "liquidity": m.get("liquidity"),
                                "closed": m.get("closed"),
                                "resolved": m.get("resolved"),
                                "resolution": m.get("resolution"),
                                "end_date": m.get("endDate"),
                                "created_at": m.get("createdAt"),
                                "updated_at": m.get("updatedAt"),
                            })

                time.sleep(RATE_LIMIT_S)

            except Exception as e:
                logger.warning(f"Gamma fetch failed for {slug}: {e}")

        processed = min(i + batch_size, len(unique_slugs))
        logger.info(f"  Processed {processed}/{len(unique_slugs)} slugs ({len(all_market_data)} records)")

    if all_market_data:
        df = pd.DataFrame(all_market_data)
        out_file = Path(output_dir) / "gamma_market_data.parquet"
        df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(f"Saved {len(df):,} Gamma market records → {out_file}")
        return df

    logger.error("No Gamma market data collected")
    return pd.DataFrame()


# ── Main collection function ──────────────────────────────────────────────

def collect_bracket_price_histories(
    df_markets: pd.DataFrame,
    output_dir: str = "data/raw/polymarket",
) -> dict:
    """
    Collect bracket price data using CLOB + Gamma API.

    Strategy:
    1. Test CLOB prices-history with small sample
    2. If CLOB works → collect full price histories
    3. Always collect Gamma API data (resolution outcomes, final prices)
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # Always collect Gamma data (most reliable, has what we need for backtesting)
    logger.info("\n--- Collecting Gamma API market data ---")
    df_gamma = collect_gamma_market_data(df_markets, output_dir)
    results["gamma_markets"] = len(df_gamma) if not df_gamma.empty else 0

    # Test CLOB availability
    logger.info("\n--- Testing CLOB price history ---")
    clob_works = test_clob_availability(df_markets, sample_size=10)

    if clob_works:
        logger.info("CLOB is returning data — collecting full price histories...")
        df_clob = collect_clob_prices(df_markets, output_dir)
        results["clob_prices"] = len(df_clob) if not df_clob.empty else 0
    else:
        logger.warning(
            "CLOB prices-history returning empty for resolved markets.\n"
            "This is a KNOWN Polymarket API issue (GitHub #189, #216).\n"
            "Using Gamma API data for backtesting (provides entry prices + outcomes)."
        )
        results["clob_prices"] = 0

    return results


# ── Main entry point (called by collect_all.py) ─────────────────────────

def collect_all_polymarket_prices(cfg: dict, df_brackets: pd.DataFrame) -> dict:
    """
    Main entry point called by collect_all.py.
    """
    output_dir = os.path.join(
        cfg.get("paths", {}).get("data_raw", "data/raw"), "polymarket"
    )
    return collect_bracket_price_histories(df_brackets, output_dir)