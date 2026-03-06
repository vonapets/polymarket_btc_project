# BTC/USDT Complete 4-Hour OHLCV Data Collection

## Overview

This script collects complete historical BTC/USDT 4-hour OHLCV (Open, High, Low, Close, Volume) data from multiple Binance sources:

1. **Historical Data (2017-08 to 2021-05)**: Downloaded from Binance Data Vision public archives
2. **Existing Data (2021-06 to 2026-01)**: Loaded from existing `btc_4h_ohlcv.csv`
3. **Recent Data (2026-01-03 to today)**: Fetched from Binance Spot API

## Quick Start

### 1. Install Dependencies

If you haven't already, install the required Python packages:

```bash
pip3 install pandas numpy requests
# OR install all project dependencies:
pip3 install -r requirements.txt
```

### 2. Run the Script

**Option A: Using the shell script (recommended)**
```bash
./collect_btc_complete.sh
```

**Option B: Direct Python execution**
```bash
python3 src/data_collection/binance_btc_complete.py
```

## Output

The script generates:

- **Output file**: `data/raw/btc_4h_ohlcv_complete.csv`
- **Log file**: `binance_btc_complete.log`
- **Format**: CSV with columns: `timestamp, open, high, low, close, volume`
- **Timestamp format**: `YYYY-MM-DD HH:MM:SS` (UTC)

### Example Output
```
timestamp,open,high,low,close,volume
2017-08-17 04:00:00,4261.48,4313.62,4261.32,4285.08,1515.814
2017-08-17 08:00:00,4285.08,4412.54,4273.69,4408.37,5813.118
...
2026-02-08 16:00:00,102450.5,102890.3,102100.0,102750.8,12345.678
```

## Features

### 1. Data Sources

- **Binance Data Vision**: No rate limits, reliable historical archives
  - URL pattern: `https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/4h/BTCUSDT-4h-YYYY-MM.zip`
  - Coverage: August 2017 to May 2021

- **Binance Spot API**: Real-time market data
  - Endpoint: `/api/v3/klines`
  - Rate limit: 1200 requests/minute
  - Coverage: Recent data (last 37 days)

### 2. Error Handling

- **Exponential backoff**: Automatic retry with increasing delays
- **Rate limit handling**: Respects HTTP 429 responses
- **Connection resilience**: Handles timeouts and connection errors
- **Checkpoint mechanism**: Resumable downloads (future enhancement)

### 3. Data Validation

The script validates:
- ✅ No duplicate timestamps
- ✅ No missing values in OHLCV columns
- ✅ No gaps in 4-hour intervals
- ✅ OHLC logic (high ≥ open/close, low ≤ open/close)
- ✅ No negative or zero prices/volumes
- ✅ Expected candle count vs. actual coverage

### 4. Logging

Comprehensive logging to both console and `binance_btc_complete.log`:
- Download progress for each monthly archive
- API request status
- Merge statistics
- Validation results
- Error messages with timestamps

## Data Coverage

### Expected Timeline
```
2017-08-17 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2026-02-08
           │                      │                      │
      Historical Data        Existing Data          Recent Data
    (Binance Data Vision)   (btc_4h_ohlcv.csv)   (Binance API)
    2017-08 to 2021-05      2021-06 to 2026-01   2026-01-03 to now
```

### Expected Candles
- **Total time span**: ~3,127 days (2017-08-17 to 2026-02-08)
- **4-hour candles per day**: 6
- **Expected total candles**: ~18,762

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'requests'"
**Solution**: Install dependencies
```bash
pip3 install requests pandas numpy
```

### Error: "Rate limited (429)"
**Solution**: The script handles this automatically with exponential backoff. Just wait.

### Error: "Connection timeout"
**Solution**: The script retries automatically. Check your internet connection if persistent.

### Warning: "Found gaps in data"
**Cause**: Binance may have had downtime or missing candles during certain periods.
**Action**: Review the log for specific gap timestamps. This is informational.

### Missing historical archives
**Cause**: Binance Data Vision occasionally has missing monthly archives.
**Action**: Check the log for which months failed. You may need to source data from alternative providers.

## Advanced Usage

### Custom Date Ranges

Edit the script to modify date ranges:

```python
# In main() function:

# Historical data (default: 2017-08 to 2021-05)
historical_df = download_historical_data(
    start_year=2018, start_month=1,  # Changed
    end_year=2021, end_month=12       # Changed
)

# Recent data (default: 2026-01-03 to today)
recent_df = fetch_recent_data_api(start_date='2026-01-01')  # Changed
```

### Checkpoint/Resume Feature

To enable checkpoint-based resumable downloads (useful for large downloads):

```python
# Load checkpoint at start of download
checkpoint = load_checkpoint()
start_month = checkpoint.get('last_month', 8)

# Save checkpoint after each successful download
save_checkpoint({'last_month': current_month})
```

## Data Quality Checks

After running the script, verify data quality:

```python
import pandas as pd

df = pd.read_csv('data/raw/btc_4h_ohlcv_complete.csv')

# Check date range
print(f"Start: {df['timestamp'].min()}")
print(f"End: {df['timestamp'].max()}")

# Check for gaps
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values('timestamp')
gaps = df['timestamp'].diff() > pd.Timedelta(hours=4)
print(f"Gaps found: {gaps.sum()}")

# Check record count
print(f"Total records: {len(df):,}")
```

## Performance

- **Historical download**: ~45 monthly archives, ~2-3 minutes
- **API fetch**: ~37 days of data, ~30 seconds
- **Merge & validation**: ~10 seconds
- **Total runtime**: ~3-4 minutes (depending on network speed)

## API Rate Limits

Binance API limits:
- **Spot API**: 1200 requests/minute, 6000 requests/5 minutes
- **Data Vision**: No rate limits (CDN-hosted static files)

The script includes automatic rate limiting (0.2s delay between API calls).

## License & Attribution

Data source: Binance (https://www.binance.com)
Data license: Check Binance's terms of service for commercial usage

## Support

For issues or questions:
1. Check the log file: `binance_btc_complete.log`
2. Review validation output
3. Verify internet connectivity
4. Ensure dependencies are installed

## Changelog

### v1.0 (2026-02-08)
- Initial release
- Support for Binance Data Vision historical archives
- Binance Spot API for recent data
- Comprehensive validation and error handling
- Detailed logging
