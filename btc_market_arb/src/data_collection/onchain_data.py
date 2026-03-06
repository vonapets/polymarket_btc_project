"""
onchain_data.py — CoinMetrics On-Chain Data Collection
=======================================================

Downloads BTC network metrics from CoinMetrics Community API (free tier).

On-chain data provides fundamentals-based signals for BTC volatility:
- Exchange flows (FlowInEx/FlowOutEx): Large inflows → selling pressure → volatility
- Active addresses: Network activity correlates with price momentum
- Hash rate changes: Miner stress can precede volatility
- MVRV ratio: Market value vs realized value indicates over/undervaluation
- Supply on exchanges: Decreasing → accumulation; increasing → distribution

CoinMetrics Community API:
    https://docs.coinmetrics.io/api/v4
    Free tier: daily data, limited metrics, no rate limit auth required.
"""

import os
import logging
from pathlib import Path
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)

COINMETRICS_BASE = "https://community-api.coinmetrics.io/v4"


def fetch_coinmetrics_timeseries(
    asset: str = "btc",
    metrics: list = None,
    start_date: str = "2017-01-01",
    end_date: Optional[str] = None,
    frequency: str = "1d",
) -> pd.DataFrame:
    """
    Fetch time series data from CoinMetrics Community API.

    Parameters
    ----------
    asset : str
        Asset identifier (e.g., 'btc', 'eth').
    metrics : list
        List of metric names to fetch.
    start_date : str
        Start date (YYYY-MM-DD).
    end_date : str, optional
        End date. Defaults to today.
    frequency : str
        Data frequency ('1d' for daily).

    Returns
    -------
    pd.DataFrame
        Time series with requested metrics.
    """
    if metrics is None:
        metrics = [
            "AdrActCnt", "TxCnt", "TxTfrCnt", "HashRate",
            "FeeTotNtv", "FlowInExNtv", "FlowOutExNtv",
            "CapMVRVCur", "SplyExNtv", "IssTotNtv",
            "ReferenceRateUSD", "CapMrktCurUSD",
            "ROI1yr", "ROI30d",
        ]

    params = {
        "assets": asset,
        "metrics": ",".join(metrics),
        "start_time": start_date,
        "frequency": frequency,
        "page_size": 10000,
    }
    if end_date:
        params["end_time"] = end_date

    all_data = []
    next_page = None

    while True:
        if next_page:
            params["next_page_token"] = next_page

        resp = requests.get(f"{COINMETRICS_BASE}/timeseries/asset-metrics", params=params)
        resp.raise_for_status()
        data = resp.json()

        rows = data.get("data", [])
        if not rows:
            break

        all_data.extend(rows)
        next_page = data.get("next_page_token")

        if not next_page:
            break

    if not all_data:
        logger.warning(f"No data returned for {asset}")
        return pd.DataFrame()

    df = pd.DataFrame(all_data)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    # Convert metric columns to numeric
    for col in df.columns:
        if col != "time" and col != "asset":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("time").reset_index(drop=True)

    return df


def collect_onchain_data(
    asset: str = "btc",
    start_date: str = "2017-01-01",
    output_dir: str = "data/raw/onchain",
    metrics: list = None,
) -> pd.DataFrame:
    """
    Collect and save on-chain data.
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Collecting CoinMetrics data for {asset} from {start_date}...")
    df = fetch_coinmetrics_timeseries(
        asset=asset, metrics=metrics, start_date=start_date
    )

    if df.empty:
        return df

    filepath = Path(output_dir) / f"coinmetrics_{asset}_timeseries.parquet"
    df.to_parquet(filepath, engine="pyarrow", index=False)
    logger.info(f"Saved {len(df)} records to {filepath}")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect_onchain_data()
