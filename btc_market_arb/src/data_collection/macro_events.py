"""
macro_events.py — Macro Event Calendar Collection
==================================================

Collects scheduled macroeconomic event dates that are known catalysts
for BTC volatility:

1. FOMC meetings (rate decisions): The single largest scheduled vol catalyst.
   Markets price in rate expectations beforehand; surprises cause jumps.

2. CPI releases: Inflation data directly influences rate expectations.
   Higher-than-expected CPI → hawkish repricing → BTC selloff.

3. Non-Farm Payrolls (NFP): Employment data, second-order impact on BTC.

These dates are used as binary features and for event-study analysis.
The feature is typically: days_to_next_fomc, is_fomc_day, is_cpi_week, etc.

Data sources:
    - FRED API (fredapi): Federal Reserve Economic Data
    - Manual/scraped FOMC calendar for exact meeting dates
    - BLS calendar for CPI release dates
"""

import os
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)


# ── FOMC Meeting Dates ─────────────────────────────────────────────
# Manually curated from Federal Reserve website. These are precise
# announcement dates. Updated through known 2025-2026 schedule.

FOMC_DATES = [
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14",
    "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13",
    "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
    "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29",
    "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16",
    "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-17",
    # 2026 (projected)
    "2026-01-28", "2026-03-18", "2026-05-06", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-16",
]

# ── CPI Release Dates ──────────────────────────────────────────────
# Bureau of Labor Statistics release schedule. CPI is typically released
# on the 2nd or 3rd Tuesday/Wednesday of the month, 8:30 AM ET.
# These are actual release dates 2023-2025, plus estimates for 2026.

CPI_DATES = [
    # 2023
    "2023-01-12", "2023-02-14", "2023-03-14", "2023-04-12",
    "2023-05-10", "2023-06-13", "2023-07-12", "2023-08-10",
    "2023-09-13", "2023-10-12", "2023-11-14", "2023-12-12",
    # 2024
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10",
    "2024-05-15", "2024-06-12", "2024-07-11", "2024-08-14",
    "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    # 2025
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
    "2025-09-10", "2025-10-14", "2025-11-12", "2025-12-10",
    # 2026 (estimates)
    "2026-01-13", "2026-02-11", "2026-03-11", "2026-04-14",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12",
    "2026-09-15", "2026-10-13", "2026-11-10", "2026-12-09",
]


def build_macro_calendar(
    output_dir: str = "data/raw/macro",
) -> pd.DataFrame:
    """
    Build a unified macro event calendar.

    Creates a daily DataFrame with binary indicators for each event type
    and distance-to-next-event features.

    Returns
    -------
    pd.DataFrame
        Columns: date, is_fomc, is_cpi, days_to_next_fomc,
                 days_to_next_cpi, days_since_last_fomc, days_since_last_cpi
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create date range covering our full history
    dates = pd.date_range("2017-01-01", "2026-12-31", freq="D")
    df = pd.DataFrame({"date": dates})

    # Parse event dates
    fomc_dates = pd.to_datetime(FOMC_DATES)
    cpi_dates = pd.to_datetime(CPI_DATES)

    # Binary indicators
    df["is_fomc"] = df["date"].isin(fomc_dates).astype(int)
    df["is_cpi"] = df["date"].isin(cpi_dates).astype(int)

    # Days to next FOMC
    fomc_series = pd.Series(fomc_dates).sort_values().reset_index(drop=True)
    cpi_series = pd.Series(cpi_dates).sort_values().reset_index(drop=True)

    def days_to_next(date, event_dates):
        future = event_dates[event_dates > date]
        if len(future) > 0:
            return (future.iloc[0] - date).days
        return None

    def days_since_last(date, event_dates):
        past = event_dates[event_dates <= date]
        if len(past) > 0:
            return (date - past.iloc[-1]).days
        return None

    logger.info("Computing distance-to-event features...")
    df["days_to_next_fomc"] = df["date"].apply(lambda d: days_to_next(d, fomc_series))
    df["days_to_next_cpi"] = df["date"].apply(lambda d: days_to_next(d, cpi_series))
    df["days_since_last_fomc"] = df["date"].apply(lambda d: days_since_last(d, fomc_series))
    df["days_since_last_cpi"] = df["date"].apply(lambda d: days_since_last(d, cpi_series))

    # FOMC week indicator (3 days before to day after)
    df["is_fomc_week"] = 0
    for fdate in fomc_dates:
        mask = (df["date"] >= fdate - pd.Timedelta(days=3)) & \
               (df["date"] <= fdate + pd.Timedelta(days=1))
        df.loc[mask, "is_fomc_week"] = 1

    # CPI week indicator
    df["is_cpi_week"] = 0
    for cdate in cpi_dates:
        mask = (df["date"] >= cdate - pd.Timedelta(days=2)) & \
               (df["date"] <= cdate + pd.Timedelta(days=1))
        df.loc[mask, "is_cpi_week"] = 1

    # Save
    filepath = Path(output_dir) / "macro_event_calendar.parquet"
    df.to_parquet(filepath, engine="pyarrow", index=False)
    logger.info(f"Saved macro calendar ({len(df)} days) to {filepath}")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_macro_calendar()
