"""
cross_asset_data.py — Traditional Market Data Collection
========================================================

Downloads daily OHLCV data for cross-asset features using Yahoo Finance.

Critical design note:
    The previous V9 model used SYNTHETIC cross-asset correlations computed
    as BTC autocorrelations (e.g., corr_spy_5d was actually corr(BTC_t, BTC_{t-5})).
    This module collects ACTUAL market data for genuine cross-asset analysis.

Assets and rationale:
    - SPY:  Equity market risk-on/off proxy. BTC correlates with equities
            during risk events (March 2020, Nov 2022, Aug 2024).
    - DXY:  US Dollar Index. Inverse correlation with BTC (strong dollar → 
            BTC sells off). Key macro regime indicator.
    - GLD:  Gold ETF. Alternative store of value. Correlation with BTC varies
            by regime (uncorrelated in normal times, positive in crisis).
    - TLT:  20+ Year Treasury Bond ETF. Rate sensitivity proxy. Inverse
            correlation with risk assets during rate hike cycles.
    - VIX:  CBOE Volatility Index. Equity implied vol benchmark. Spikes in
            VIX often coincide with BTC volatility events.
    - QQQ:  Nasdaq-100 ETF. Tech-heavy, higher BTC correlation than SPY.
    - ETH:  (collected separately via Binance) Primary crypto cross-asset.

Temporal alignment:
    Traditional markets trade M-F 9:30-16:00 ET. Crypto is 24/7.
    For daily features, we align to the MOST RECENT trad-fi close
    available at each crypto timestamp. This avoids look-ahead bias:
    
    - Weekend crypto bars get Friday's close
    - Monday pre-market crypto gets Friday's close
    - Monday 16:00 ET+ crypto gets Monday's close
    
    This alignment is handled in data_processing/temporal_alignment.py.
"""

import os
import logging
from pathlib import Path
from typing import Optional

import yfinance as yf
import pandas as pd

logger = logging.getLogger(__name__)

# Default symbols and their descriptions
DEFAULT_SYMBOLS = {
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq-100 ETF",
    "DX-Y.NYB": "US Dollar Index",
    "GLD": "Gold ETF",
    "TLT": "20+ Year Treasury Bond ETF",
    "^VIX": "CBOE Volatility Index",
}


def collect_single_asset(
    symbol: str,
    start_date: str = "2017-01-01",
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download daily OHLCV data for a single asset from Yahoo Finance.

    Parameters
    ----------
    symbol : str
        Yahoo Finance ticker symbol.
    start_date : str
        Start date (YYYY-MM-DD).
    end_date : str, optional
        End date. Defaults to today.

    Returns
    -------
    pd.DataFrame
        Daily OHLCV with columns: open, high, low, close, volume, adj_close.
        Index: date (UTC-localized).
    """
    logger.info(f"Downloading {symbol} from {start_date}...")

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, end=end_date, auto_adjust=False)

    if df.empty:
        logger.warning(f"No data returned for {symbol}")
        return pd.DataFrame()

    # Standardize column names
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # Keep relevant columns
    keep_cols = ["open", "high", "low", "close", "volume"]
    if "adj_close" in df.columns:
        keep_cols.append("adj_close")
    elif "adj close" in df.columns:
        df = df.rename(columns={"adj close": "adj_close"})
        keep_cols.append("adj_close")

    available = [c for c in keep_cols if c in df.columns]
    df = df[available]

    # Ensure UTC timezone
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df.index.name = "date"

    logger.info(f"  {symbol}: {len(df)} daily bars ({df.index.min().date()} to {df.index.max().date()})")

    return df


def collect_all_cross_asset_data(
    symbols: Optional[dict] = None,
    start_date: str = "2017-01-01",
    output_dir: str = "data/raw/cross_asset",
) -> dict:
    """
    Collect daily data for all cross-asset symbols.

    Saves individual parquet files per symbol, plus a combined
    aligned DataFrame with prefixed column names.

    Parameters
    ----------
    symbols : dict, optional
        {symbol: description} mapping. Defaults to DEFAULT_SYMBOLS.

    Returns
    -------
    dict
        {symbol: DataFrame} mapping.
    """
    os.makedirs(output_dir, exist_ok=True)

    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    results = {}
    for symbol, description in symbols.items():
        try:
            df = collect_single_asset(symbol, start_date=start_date)
            if not df.empty:
                # Save individual file
                safe_name = symbol.replace("^", "").replace(".", "_").replace("-", "_").lower()
                filepath = Path(output_dir) / f"{safe_name}_daily.parquet"
                df.to_parquet(filepath, engine="pyarrow")
                results[symbol] = df
        except Exception as e:
            logger.error(f"Failed to collect {symbol}: {e}")
            continue

    # Create combined DataFrame with prefixed columns
    if results:
        combined_parts = []
        for symbol, df in results.items():
            prefix = symbol.replace("^", "").replace(".", "_").replace("-", "_").lower()
            # Use close price as primary feature
            renamed = df[["close"]].rename(columns={"close": f"{prefix}_close"})
            if "volume" in df.columns:
                renamed[f"{prefix}_volume"] = df["volume"]
            combined_parts.append(renamed)

        combined = pd.concat(combined_parts, axis=1)
        combined = combined.sort_index()

        filepath = Path(output_dir) / "cross_asset_combined.parquet"
        combined.to_parquet(filepath, engine="pyarrow")
        logger.info(f"Saved combined cross-asset data: {combined.shape} to {filepath}")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect_all_cross_asset_data()
