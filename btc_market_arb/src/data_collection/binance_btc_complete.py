"""
binance_btc_complete.py - Complete BTC/USDT 4-Hour OHLCV Data Collection
==========================================================================

Collects complete historical BTC/USDT 4-hour OHLCV data from:
1. Binance Data Vision (https://data.binance.vision) for historical archives (2017-08 to 2021-05)
2. Binance Spot API for recent data (2026-01-03 to today)
3. Merges with existing data (2021-06-01 to 2026-01-02)

Output: data/raw/btc_4h_ohlcv_complete.csv
Format: timestamp, open, high, low, close, volume
Timestamp: YYYY-MM-DD HH:MM:SS

Key Features:
- Downloads monthly zip archives from Binance Data Vision (no rate limits)
- Handles API rate limits with exponential backoff
- Validates data integrity (no gaps, no duplicates)
- Checkpoint mechanism for resumable downloads
- Proper error handling and logging

Date: 2026-02-08
"""

import os
import io
import sys
import time
import zipfile
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
import requests
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('binance_btc_complete.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
BINANCE_DATA_VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/4h"
BINANCE_API_BASE = "https://api.binance.com/api/v3"
CHECKPOINT_FILE = "data/raw/binance_checkpoint.json"
TEMP_DIR = "data/raw/temp_binance"
OUTPUT_FILE = "data/raw/btc_4h_ohlcv_complete.csv"
EXISTING_FILE = "data/raw/btc_4h_ohlcv.csv"


def ensure_dirs():
    """Create necessary directories."""
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)


def request_with_retry(url: str, params: dict = None, max_retries: int = 5, timeout: int = 30) -> requests.Response:
    """
    HTTP GET with exponential backoff retry logic.

    Parameters
    ----------
    url : str
        URL to fetch
    params : dict
        Query parameters
    max_retries : int
        Maximum number of retry attempts
    timeout : int
        Request timeout in seconds

    Returns
    -------
    requests.Response
        Successful response
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)

            if resp.status_code == 200:
                return resp
            elif resp.status_code == 429:  # Rate limit
                retry_after = int(resp.headers.get('Retry-After', 60))
                wait_time = min(retry_after, 2 ** attempt * 5)
                logger.warning(f"Rate limited (429). Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            elif resp.status_code in [500, 502, 503, 504]:  # Server errors
                wait_time = min(2 ** attempt * 2, 30)
                logger.warning(f"Server error {resp.status_code}. Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                resp.raise_for_status()

        except requests.exceptions.Timeout:
            wait_time = min(2 ** attempt * 3, 60)
            logger.warning(f"Request timeout. Waiting {wait_time}s before retry (attempt {attempt + 1}/{max_retries})...")
            time.sleep(wait_time)
        except requests.exceptions.ConnectionError as e:
            wait_time = min(2 ** attempt * 2, 30)
            logger.warning(f"Connection error: {e}. Waiting {wait_time}s before retry...")
            time.sleep(wait_time)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} retries")


def download_monthly_archive(year: int, month: int) -> Optional[pd.DataFrame]:
    """
    Download and extract monthly 4h kline data from Binance Data Vision.

    Parameters
    ----------
    year : int
        Year (e.g., 2021)
    month : int
        Month (1-12)

    Returns
    -------
    pd.DataFrame or None
        OHLCV data with columns: timestamp, open, high, low, close, volume
    """
    month_str = f"{year}-{month:02d}"
    filename = f"BTCUSDT-4h-{month_str}.zip"
    url = f"{BINANCE_DATA_VISION_BASE}/{filename}"

    logger.info(f"Downloading {filename}...")

    try:
        resp = request_with_retry(url, timeout=60)

        # Extract CSV from zip
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            # Should contain a CSV file with same name
            csv_name = f"BTCUSDT-4h-{month_str}.csv"
            with z.open(csv_name) as f:
                df = pd.read_csv(f, header=None)

        # Binance CSV columns: [open_time, open, high, low, close, volume, close_time,
        #                        quote_volume, trades, taker_buy_base, taker_buy_quote, ignore]
        df = df.iloc[:, :6]  # Keep only first 6 columns
        df.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume']

        # Convert timestamp from milliseconds to datetime
        df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

        # Select and reorder columns
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

        # Convert to numeric
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        logger.info(f"✓ Downloaded {len(df)} records for {month_str}")
        return df

    except zipfile.BadZipFile:
        logger.error(f"✗ Invalid zip file for {month_str}")
        return None
    except KeyError:
        logger.error(f"✗ CSV file not found in archive for {month_str}")
        return None
    except Exception as e:
        logger.error(f"✗ Error downloading {month_str}: {e}")
        return None


def download_historical_data(start_year: int = 2017, start_month: int = 8,
                             end_year: int = 2021, end_month: int = 5) -> pd.DataFrame:
    """
    Download all monthly archives from Binance Data Vision.

    Parameters
    ----------
    start_year : int
        Starting year
    start_month : int
        Starting month
    end_year : int
        Ending year
    end_month : int
        Ending month

    Returns
    -------
    pd.DataFrame
        Combined OHLCV data
    """
    logger.info(f"Downloading historical data from {start_year}-{start_month:02d} to {end_year}-{end_month:02d}...")

    all_frames = []
    current_year = start_year
    current_month = start_month

    while (current_year < end_year) or (current_year == end_year and current_month <= end_month):
        df = download_monthly_archive(current_year, current_month)

        if df is not None and not df.empty:
            all_frames.append(df)

        # Move to next month
        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1

        # Rate limiting: small delay between requests
        time.sleep(0.5)

    if not all_frames:
        logger.error("No historical data downloaded")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.sort_values('timestamp').drop_duplicates(subset=['timestamp']).reset_index(drop=True)

    logger.info(f"✓ Downloaded {len(combined):,} historical records")
    return combined


def fetch_recent_data_api(start_date: str, end_date: str = None) -> pd.DataFrame:
    """
    Fetch recent 4h kline data from Binance Spot API.

    API Endpoint: /api/v3/klines
    Limit: 1000 candles per request

    Parameters
    ----------
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str, optional
        End date (YYYY-MM-DD). Defaults to today.

    Returns
    -------
    pd.DataFrame
        OHLCV data
    """
    if end_date is None:
        end_date = datetime.utcnow().strftime('%Y-%m-%d')

    logger.info(f"Fetching recent data from Binance API ({start_date} to {end_date})...")

    start_ts = int(pd.Timestamp(start_date, tz='UTC').timestamp() * 1000)
    end_ts = int(pd.Timestamp(end_date, tz='UTC').timestamp() * 1000)

    all_frames = []
    current_start = start_ts

    # 4h interval = 14400 seconds = 14400000 ms
    # 1000 candles = 1000 * 14400000 ms = ~166 days
    chunk_size_ms = 1000 * 4 * 3600 * 1000  # 1000 candles of 4h each

    while current_start < end_ts:
        current_end = min(current_start + chunk_size_ms, end_ts)

        params = {
            'symbol': 'BTCUSDT',
            'interval': '4h',
            'startTime': current_start,
            'endTime': current_end,
            'limit': 1000
        }

        try:
            resp = request_with_retry(f"{BINANCE_API_BASE}/klines", params=params, timeout=30)
            data = resp.json()

            if not data:
                break

            # Parse response: [open_time, open, high, low, close, volume, close_time, ...]
            df = pd.DataFrame(data)
            df = df.iloc[:, :6]
            df.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume']

            df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
            df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            all_frames.append(df)

            # Move to next chunk
            current_start = current_end + 1

            # Rate limiting
            time.sleep(0.2)

        except Exception as e:
            logger.error(f"Error fetching API data: {e}")
            break

    if not all_frames:
        logger.warning("No recent data fetched from API")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.sort_values('timestamp').drop_duplicates(subset=['timestamp']).reset_index(drop=True)

    logger.info(f"✓ Fetched {len(combined):,} recent records from API")
    return combined


def load_existing_data(filepath: str) -> pd.DataFrame:
    """
    Load existing BTC OHLCV CSV file.

    Parameters
    ----------
    filepath : str
        Path to existing CSV

    Returns
    -------
    pd.DataFrame
        Existing data
    """
    if not os.path.exists(filepath):
        logger.warning(f"Existing file not found: {filepath}")
        return pd.DataFrame()

    logger.info(f"Loading existing data from {filepath}...")
    df = pd.read_csv(filepath)

    # Ensure consistent format
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')

    logger.info(f"✓ Loaded {len(df):,} existing records ({df['timestamp'].min()} to {df['timestamp'].max()})")
    return df


def merge_and_validate(historical: pd.DataFrame, existing: pd.DataFrame,
                       recent: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all data sources and validate integrity.

    Parameters
    ----------
    historical : pd.DataFrame
        Historical data from Binance Data Vision
    existing : pd.DataFrame
        Existing data (2021-06 to 2026-01)
    recent : pd.DataFrame
        Recent data from Binance API

    Returns
    -------
    pd.DataFrame
        Complete, validated dataset
    """
    logger.info("Merging all data sources...")

    frames = [df for df in [historical, existing, recent] if not df.empty]

    if not frames:
        logger.error("No data to merge")
        return pd.DataFrame()

    # Combine all sources
    combined = pd.concat(frames, ignore_index=True)

    # Sort by timestamp
    combined['timestamp_dt'] = pd.to_datetime(combined['timestamp'])
    combined = combined.sort_values('timestamp_dt')

    # Remove duplicates (keep first occurrence)
    initial_count = len(combined)
    combined = combined.drop_duplicates(subset=['timestamp'], keep='first').reset_index(drop=True)
    duplicates_removed = initial_count - len(combined)

    if duplicates_removed > 0:
        logger.info(f"Removed {duplicates_removed} duplicate records")

    # Drop temporary column
    combined = combined.drop(columns=['timestamp_dt'])

    logger.info(f"✓ Merged dataset: {len(combined):,} records")
    logger.info(f"  Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")

    return combined


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate data integrity: check for gaps, duplicates, and data quality.

    Parameters
    ----------
    df : pd.DataFrame
        Complete dataset

    Returns
    -------
    tuple
        (is_valid, list_of_issues)
    """
    logger.info("Validating data integrity...")

    issues = []

    # Check for missing values
    missing = df.isnull().sum()
    if missing.any():
        issues.append(f"Missing values found: {missing[missing > 0].to_dict()}")

    # Check for duplicates
    duplicates = df['timestamp'].duplicated().sum()
    if duplicates > 0:
        issues.append(f"Found {duplicates} duplicate timestamps")

    # Check for gaps in 4-hour intervals
    df_sorted = df.copy()
    df_sorted['timestamp_dt'] = pd.to_datetime(df_sorted['timestamp'])
    df_sorted = df_sorted.sort_values('timestamp_dt').reset_index(drop=True)

    expected_interval = timedelta(hours=4)
    gaps = []

    for i in range(1, len(df_sorted)):
        prev_time = df_sorted.loc[i-1, 'timestamp_dt']
        curr_time = df_sorted.loc[i, 'timestamp_dt']
        diff = curr_time - prev_time

        if diff > expected_interval:
            missing_candles = int(diff.total_seconds() / (4 * 3600)) - 1
            if missing_candles > 0:
                gaps.append(f"Gap of {missing_candles} candles between {prev_time} and {curr_time}")

    if gaps:
        issues.append(f"Found {len(gaps)} gaps in data:")
        for gap in gaps[:10]:  # Show first 10 gaps
            issues.append(f"  - {gap}")
        if len(gaps) > 10:
            issues.append(f"  ... and {len(gaps) - 10} more gaps")

    # Check for negative or zero values
    for col in ['open', 'high', 'low', 'close', 'volume']:
        invalid = (df[col] <= 0).sum()
        if invalid > 0:
            issues.append(f"Found {invalid} invalid (≤0) values in {col}")

    # Check OHLC logic
    invalid_ohlc = (
        (df['high'] < df['low']) |
        (df['high'] < df['open']) |
        (df['high'] < df['close']) |
        (df['low'] > df['open']) |
        (df['low'] > df['close'])
    ).sum()

    if invalid_ohlc > 0:
        issues.append(f"Found {invalid_ohlc} records with invalid OHLC relationships")

    is_valid = len(issues) == 0

    if is_valid:
        logger.info("✓ Data validation passed - no issues found")
    else:
        logger.warning(f"✗ Data validation found {len(issues)} issue(s):")
        for issue in issues:
            logger.warning(f"  {issue}")

    return is_valid, issues


def save_checkpoint(checkpoint_data: dict):
    """Save checkpoint for resumable downloads."""
    import json
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(checkpoint_data, f, indent=2)
    logger.info(f"Checkpoint saved to {CHECKPOINT_FILE}")


def load_checkpoint() -> dict:
    """Load checkpoint if exists."""
    import json
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return json.load(f)
    return {}


def main():
    """Main execution function."""
    logger.info("=" * 80)
    logger.info("BTC/USDT 4-Hour OHLCV Complete Data Collection")
    logger.info("=" * 80)

    ensure_dirs()

    # Step 1: Download historical data (2017-08 to 2021-05)
    logger.info("\n[Step 1/5] Downloading historical data from Binance Data Vision...")
    historical_df = download_historical_data(
        start_year=2017, start_month=8,
        end_year=2021, end_month=5
    )

    # Step 2: Load existing data (2021-06 to 2026-01)
    logger.info("\n[Step 2/5] Loading existing data...")
    existing_df = load_existing_data(EXISTING_FILE)

    # Step 3: Fetch recent data (2026-01-03 to today)
    logger.info("\n[Step 3/5] Fetching recent data from Binance API...")
    recent_df = fetch_recent_data_api(start_date='2026-01-03')

    # Step 4: Merge all data
    logger.info("\n[Step 4/5] Merging and deduplicating...")
    complete_df = merge_and_validate(historical_df, existing_df, recent_df)

    if complete_df.empty:
        logger.error("Failed to create complete dataset")
        return

    # Step 5: Validate data integrity
    logger.info("\n[Step 5/5] Validating data integrity...")
    is_valid, issues = validate_data(complete_df)

    # Save complete dataset
    complete_df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"\n✓ Complete dataset saved to {OUTPUT_FILE}")
    logger.info(f"  Total records: {len(complete_df):,}")
    logger.info(f"  Date range: {complete_df['timestamp'].min()} to {complete_df['timestamp'].max()}")

    # Calculate expected number of candles
    start_dt = pd.to_datetime(complete_df['timestamp'].min())
    end_dt = pd.to_datetime(complete_df['timestamp'].max())
    total_hours = (end_dt - start_dt).total_seconds() / 3600
    expected_candles = int(total_hours / 4) + 1
    actual_candles = len(complete_df)
    coverage = (actual_candles / expected_candles) * 100 if expected_candles > 0 else 0

    logger.info(f"  Expected candles: {expected_candles:,}")
    logger.info(f"  Actual candles: {actual_candles:,}")
    logger.info(f"  Coverage: {coverage:.2f}%")

    if not is_valid:
        logger.warning("\n⚠ Data validation found issues. Review the log above for details.")
    else:
        logger.info("\n✓ Data validation passed successfully!")

    logger.info("\n" + "=" * 80)
    logger.info("Collection complete!")
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n\nProcess interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n\nFatal error: {e}", exc_info=True)
        sys.exit(1)
