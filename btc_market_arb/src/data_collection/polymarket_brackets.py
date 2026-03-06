"""
polymarket_brackets.py — Polymarket Bracket Market Metadata
============================================================

Collects and structures BTC bracket market metadata from Polymarket's
Gamma API. Bracket markets ask "Will BTC be between $X and $Y on date Z?"
and resolve to $1.00 or $0.00 based on the Binance BTC/USDT price at
12:00 PM ET on the resolution date.

Market Structure (as of 2025):
    Each daily BTC bracket event consists of ~7-11 markets:
    - 1 lower tail: "Will BTC be less than $L?"
    - 5-9 interior brackets: "Will BTC be between $L_i and $U_i?"
    - 1 upper tail: "Will BTC be greater than $U?"
    
    Typical bracket width: $2,000
    These form a partition of the real line → probabilities must sum to 1.

Key Finding from Data Exploration:
    - BTC bracket markets (multi-bracket format) began Feb 21, 2025
    - Earlier markets (2021-2024) were simple binary "above $X" questions
    - The neg_risk=True flag indicates markets within the same event
      that form a complete partition (enabling negative risk positions)

Data Sources:
    1. btc_bracket_markets_2025.csv (provided): Scraped market metadata
    2. Gamma API (live): For ongoing collection of new markets
    3. CLOB API prices-history: Historical token prices (see polymarket_prices.py)

Gamma API Reference:
    https://docs.polymarket.com/developers/gamma-markets-api/overview
"""

import os
import re
import logging
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

GAMMA_BASE = "https://gamma-api.polymarket.com"


def fetch_markets(
    slug_contains: str = "bitcoin-price",
    closed: Optional[bool] = None,
    limit: int = 100,
    offset: int = 0,
) -> list:
    """
    Fetch markets from Polymarket Gamma API with filtering.

    Parameters
    ----------
    slug_contains : str
        Filter markets by slug pattern.
    closed : bool, optional
        If True, only closed markets; if False, only open.
    limit : int
        Results per page (max 100).
    offset : int
        Pagination offset.

    Returns
    -------
    list of dict
        Market metadata from Gamma API.
    """
    params = {"limit": limit, "offset": offset}
    if slug_contains:
        params["slug"] = slug_contains
    if closed is not None:
        params["closed"] = str(closed).lower()

    resp = requests.get(f"{GAMMA_BASE}/markets", params=params)
    resp.raise_for_status()
    return resp.json()


def fetch_all_btc_bracket_markets(
    output_dir: str = "data/raw/polymarket",
) -> pd.DataFrame:
    """
    Fetch ALL BTC bracket markets from Gamma API with pagination.

    Iterates through pages until no more results.
    """
    os.makedirs(output_dir, exist_ok=True)

    all_markets = []
    offset = 0
    limit = 100

    logger.info("Fetching BTC bracket markets from Gamma API...")
    while True:
        markets = fetch_markets(
            slug_contains="bitcoin-price",
            limit=limit,
            offset=offset,
        )
        if not markets:
            break

        all_markets.extend(markets)
        offset += limit
        logger.info(f"  Fetched {len(all_markets)} markets so far...")

        if len(markets) < limit:
            break

    if not all_markets:
        logger.warning("No markets found via API")
        return pd.DataFrame()

    df = pd.DataFrame(all_markets)
    filepath = Path(output_dir) / "btc_bracket_markets_gamma.parquet"
    df.to_parquet(filepath, engine="pyarrow", index=False)
    logger.info(f"Saved {len(df)} markets to {filepath}")

    return df


def parse_bracket_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse bracket market data into structured format with:
    - Event grouping (by resolution_date)
    - Bracket ordering (by lower_bound)
    - Bracket type classification (lower_tail, interior, upper_tail)

    Parameters
    ----------
    df : pd.DataFrame
        Raw bracket market data (from CSV or API).

    Returns
    -------
    pd.DataFrame
        Structured bracket data with additional columns:
        - event_id: unique identifier per resolution date
        - bracket_type: 'lower_tail', 'interior', 'upper_tail'
        - bracket_width: upper_bound - lower_bound
        - bracket_center: midpoint of bracket
        - n_brackets: total brackets in this event
    """
    df = df.copy()

    # Ensure numeric bounds
    df["lower_bound"] = pd.to_numeric(df["lower_bound"], errors="coerce")
    df["upper_bound"] = pd.to_numeric(df["upper_bound"], errors="coerce")

    # Parse resolution date
    if "resolution_date" in df.columns:
        df["resolution_date"] = pd.to_datetime(df["resolution_date"], errors="coerce")

    # Classify bracket types
    # Lower tail: lower_bound == 0 (or very small)
    # Upper tail: upper_bound == 999999 (or very large)
    # Interior: everything else
    def classify_bracket(row):
        if row["lower_bound"] <= 1:
            return "lower_tail"
        elif row["upper_bound"] >= 500000:
            return "upper_tail"
        else:
            return "interior"

    df["bracket_type"] = df.apply(classify_bracket, axis=1)

    # Bracket width (for interior brackets only)
    df["bracket_width"] = np.where(
        df["bracket_type"] == "interior",
        df["upper_bound"] - df["lower_bound"],
        np.nan,
    )

    # Bracket center
    df["bracket_center"] = np.where(
        df["bracket_type"] == "interior",
        (df["upper_bound"] + df["lower_bound"]) / 2,
        np.where(
            df["bracket_type"] == "lower_tail",
            df["upper_bound"],  # Center at upper bound for lower tail
            df["lower_bound"],  # Center at lower bound for upper tail
        ),
    )

    # Group by resolution date → event
    if "resolution_date" in df.columns:
        event_groups = df.groupby("resolution_date")
        df["n_brackets"] = df["resolution_date"].map(event_groups.size())

        # Create event_id
        dates_sorted = sorted(df["resolution_date"].dropna().unique())
        date_to_id = {d: i for i, d in enumerate(dates_sorted)}
        df["event_id"] = df["resolution_date"].map(date_to_id)

    # Sort within each event by lower_bound
    df = df.sort_values(["resolution_date", "lower_bound"]).reset_index(drop=True)

    return df


def load_and_parse_brackets(
    csv_path: str = "data/raw/polymarket/btc_bracket_markets_2025.csv",
) -> pd.DataFrame:
    """
    Load existing bracket CSV and parse into structured format.

    This is the primary entry point for the existing dataset.
    """
    logger.info(f"Loading bracket data from {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} records")

    # Filter to actual bracket markets (neg_risk=True indicates partitioned events)
    # Also include non-neg_risk for completeness
    df_parsed = parse_bracket_structure(df)

    # Separate actual bracket events (multiple brackets per date) from
    # binary above/below markets (single market per question)
    bracket_events = df_parsed.groupby("resolution_date").filter(
        lambda g: len(g) >= 3  # At least 3 brackets = real bracket event
    )

    binary_events = df_parsed.groupby("resolution_date").filter(
        lambda g: len(g) < 3
    )

    n_bracket_events = bracket_events["resolution_date"].nunique()
    n_binary_events = binary_events["resolution_date"].nunique()

    logger.info(
        f"Parsed into {n_bracket_events} bracket events "
        f"({len(bracket_events)} markets) and "
        f"{n_binary_events} binary events ({len(binary_events)} markets)"
    )

    return df_parsed


def extract_event_summary(df_brackets: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize each bracket event for analysis.

    Returns one row per event with: resolution_date, n_brackets,
    center_price (median bracket center), bracket_width, total_volume,
    first_bracket_lower, last_bracket_upper.
    """
    brackets_only = df_brackets[df_brackets["bracket_type"] == "interior"]

    summary = brackets_only.groupby("resolution_date").agg(
        n_brackets=("bracket_type", "count"),
        bracket_width=("bracket_width", "median"),
        center_price=("bracket_center", "median"),
        min_lower=("lower_bound", "min"),
        max_upper=("upper_bound", "max"),
        total_volume=("volume", "sum"),
    ).reset_index()

    # Add tail counts
    tails = df_brackets[df_brackets["bracket_type"].isin(["lower_tail", "upper_tail"])]
    tail_counts = tails.groupby("resolution_date").size().rename("n_tails")
    summary = summary.merge(tail_counts, on="resolution_date", how="left")
    summary["n_total"] = summary["n_brackets"] + summary["n_tails"].fillna(0)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Parse existing bracket data
    df = load_and_parse_brackets()

    # Show summary
    summary = extract_event_summary(df)
    print("\nBracket Event Summary:")
    print(summary.to_string(index=False))
