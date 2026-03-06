#!/bin/bash
# Collect complete BTC/USDT 4-hour OHLCV data from Binance
# Run this script from the project root directory

cd "$(dirname "$0")"

echo "======================================================================"
echo "BTC/USDT 4-Hour OHLCV Complete Data Collection"
echo "======================================================================"
echo ""
echo "This script will:"
echo "  1. Download historical data from Binance Data Vision (2017-08 to 2021-05)"
echo "  2. Load existing data (2021-06 to 2026-01)"
echo "  3. Fetch recent data from Binance API (2026-01-03 to today)"
echo "  4. Merge and validate all data"
echo "  5. Save to data/raw/btc_4h_ohlcv_complete.csv"
echo ""
echo "Press Ctrl+C to cancel, or press Enter to continue..."
read

python3 src/data_collection/binance_btc_complete.py

echo ""
echo "======================================================================"
echo "Done! Check the output at data/raw/btc_4h_ohlcv_complete.csv"
echo "======================================================================"
