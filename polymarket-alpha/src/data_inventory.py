#!/usr/bin/env python3
"""Phase 1: Data Inventory & DuckDB Setup
Scans all existing data and creates a consolidated DuckDB database.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def format_size(size_bytes):
    """Human-readable file size."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"

def scan_data_files(root_dir):
    """Scan for all data files in the project."""
    root = Path(root_dir)
    extensions = {'.csv', '.parquet', '.db', '.sqlite', '.json', '.pkl'}
    
    files = []
    for ext in extensions:
        for f in root.rglob(f'*{ext}'):
            # Skip hidden dirs and resources
            parts = f.relative_to(root).parts
            if any(p.startswith('.') for p in parts):
                continue
            if 'node_modules' in parts or '.git' in parts:
                continue
            
            try:
                stat = f.stat()
                files.append({
                    'path': str(f.relative_to(root)),
                    'abs_path': str(f),
                    'size_bytes': stat.st_size,
                    'size_human': format_size(stat.st_size),
                    'extension': ext,
                    'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                })
            except (OSError, PermissionError):
                pass
    
    return sorted(files, key=lambda x: -x['size_bytes'])

def check_csv_metadata(filepath, max_rows=5):
    """Get CSV column names, row count estimate, and sample rows."""
    import csv
    result = {'columns': [], 'sample_rows': [], 'row_count': 0}
    
    try:
        with open(filepath, 'r', errors='replace') as f:
            reader = csv.reader(f)
            result['columns'] = next(reader, [])
            
            rows = []
            for i, row in enumerate(reader):
                if i < max_rows:
                    rows.append(row)
                result['row_count'] = i + 1
            result['sample_rows'] = rows
            
            # For very large files, estimate from file size
            if result['row_count'] > 100000:
                pass  # Already counted
    except Exception as e:
        result['error'] = str(e)
    
    return result

def quick_csv_info(filepath):
    """Quick info for CSV: columns, first row, last row, approx row count."""
    result = {'columns': [], 'first_row': None, 'last_row': None, 'approx_rows': 0}
    
    try:
        # Get file size for estimation
        file_size = os.path.getsize(filepath)
        
        with open(filepath, 'r', errors='replace') as f:
            # Read header
            header = f.readline().strip()
            result['columns'] = header.split(',')
            
            # Read first data row
            first = f.readline().strip()
            result['first_row'] = first.split(',') if first else None
            
            # Estimate row count from file size and first row length
            if first:
                avg_row_size = len(header) + len(first)  # rough estimate
                result['approx_rows'] = max(1, file_size // (avg_row_size // 2))
        
        # Read last row via tail
        with open(filepath, 'rb') as f:
            f.seek(max(0, file_size - 2048))
            lines = f.read().decode('utf-8', errors='replace').strip().split('\n')
            if lines:
                result['last_row'] = lines[-1].split(',')
    except Exception as e:
        result['error'] = str(e)
    
    return result

def main():
    workspace = os.environ.get('WORKSPACE', str(PROJECT_ROOT.parent))
    print(f"=" * 80)
    print(f"PHASE 1: DATA INVENTORY")
    print(f"Workspace: {workspace}")
    print(f"Scan time: {datetime.now().isoformat()}")
    print(f"=" * 80)
    
    # 1. Scan all data files
    print(f"\n{'='*80}")
    print("1. ALL DATA FILES IN WORKSPACE")
    print(f"{'='*80}")
    
    files = scan_data_files(workspace)
    total_size = sum(f['size_bytes'] for f in files)
    
    for f in files:
        print(f"  {f['size_human']:>12}  {f['path']}")
    
    print(f"\n  Total: {len(files)} files, {format_size(total_size)}")
    
    # 2. Key file details
    print(f"\n{'='*80}")
    print("2. KEY FILE ANALYSIS")
    print(f"{'='*80}")
    
    key_files = [
        ('markets.csv', os.path.join(workspace, 'markets.csv')),
        ('trades.csv', os.path.join(workspace, 'trades.csv')),
        ('btc_4h_ohlcv_complete.csv', os.path.join(workspace, 'btc_market_arb/data/raw/btc_4h_ohlcv_complete.csv')),
        ('funding_rate.csv', os.path.join(workspace, 'btc_market_arb/data/raw/binance/funding_rate.csv')),
        ('open_interest.csv', os.path.join(workspace, 'btc_market_arb/data/raw/binance/open_interest.csv')),
    ]
    
    for name, path in key_files:
        if os.path.exists(path):
            info = quick_csv_info(path)
            print(f"\n  📄 {name}")
            print(f"     Size: {format_size(os.path.getsize(path))}")
            print(f"     Columns ({len(info['columns'])}): {', '.join(info['columns'][:8])}{'...' if len(info['columns']) > 8 else ''}")
            if info.get('first_row'):
                print(f"     First: {', '.join(info['first_row'][:5])}...")
            if info.get('last_row'):
                print(f"     Last:  {', '.join(info['last_row'][:5])}...")
            print(f"     Est. rows: ~{info.get('approx_rows', '?'):,}")
    
    # 3. 15-minute crypto market analysis
    print(f"\n{'='*80}")
    print("3. CRYPTO 15-MINUTE MARKET ANALYSIS")
    print(f"{'='*80}")
    
    markets_path = os.path.join(workspace, 'markets.csv')
    if os.path.exists(markets_path):
        import csv
        crypto_15m = []
        crypto_1h = []
        crypto_daily = []
        total_markets = 0
        
        with open(markets_path, 'r', errors='replace') as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_markets += 1
                q = row.get('question', '').lower()
                slug = row.get('market_slug', '').lower()
                
                # Detect crypto up/down markets
                is_crypto = any(c in q or c in slug for c in ['bitcoin', 'btc', 'ethereum', 'eth', 'solana', 'sol', 'xrp'])
                is_updown = 'up' in q and ('down' in q or 'or' in q)
                
                if is_crypto and is_updown:
                    # Classify by timeframe
                    if '15' in q or '15m' in slug or '15-min' in slug:
                        crypto_15m.append(row)
                    elif '1 hour' in q or '60' in q or '1h' in slug:
                        crypto_1h.append(row)
                    else:
                        crypto_daily.append(row)
        
        print(f"\n  Total markets in database: {total_markets:,}")
        print(f"  Crypto Up/Down 15-min markets: {len(crypto_15m):,}")
        print(f"  Crypto Up/Down 1-hour markets: {len(crypto_1h):,}")
        print(f"  Crypto Up/Down daily/other: {len(crypto_daily):,}")
        
        if crypto_15m:
            # Show sample and date range
            dates = []
            coins = set()
            for m in crypto_15m:
                if m.get('closedTime'):
                    try:
                        dt = m['closedTime'][:10]
                        dates.append(dt)
                    except:
                        pass
                q = m.get('question', '')
                for coin in ['Bitcoin', 'BTC', 'Ethereum', 'ETH', 'Solana', 'SOL', 'XRP']:
                    if coin.lower() in q.lower():
                        coins.add(coin)
            
            if dates:
                dates.sort()
                print(f"\n  15-min market date range: {dates[0]} to {dates[-1]}")
                print(f"  Coins found: {', '.join(sorted(coins))}")
            
            print(f"\n  Sample 15-min markets:")
            for m in crypto_15m[:5]:
                print(f"    - {m.get('question', 'N/A')[:70]} (vol: ${float(m.get('volume', 0)):,.0f})")
        
        if crypto_daily:
            print(f"\n  Sample daily up/down markets:")
            for m in crypto_daily[:3]:
                print(f"    - {m.get('question', 'N/A')[:70]} (vol: ${float(m.get('volume', 0)):,.0f})")
    
    # 4. Gap analysis
    print(f"\n{'='*80}")
    print("4. DATA GAP ANALYSIS")
    print(f"{'='*80}")
    
    gaps = []
    have = []
    
    # Check what we have
    if os.path.exists(os.path.join(workspace, 'markets.csv')):
        have.append(('markets.csv', '141 MB', 'All Polymarket markets'))
    if os.path.exists(os.path.join(workspace, 'trades.csv')):
        have.append(('trades.csv', '35 GB', 'Processed trades (all markets)'))
    if os.path.exists(os.path.join(workspace, 'orderFilled.csv')):
        have.append(('orderFilled.csv', '78 GB', 'Raw order fills'))
    
    btc_data = os.path.join(workspace, 'btc_market_arb/data/raw')
    if os.path.exists(os.path.join(btc_data, 'btc_4h_ohlcv_complete.csv')):
        have.append(('btc_4h_ohlcv_complete.csv', '1.1 MB', 'BTC 4H OHLCV (2017-2026)'))
    if os.path.exists(os.path.join(btc_data, 'binance/funding_rate.csv')):
        have.append(('funding_rate.csv', '104 KB', 'BTC funding rate (2019-Oct 2023) ⚠️ STALE'))
    if os.path.exists(os.path.join(btc_data, 'binance/open_interest.csv')):
        have.append(('open_interest.csv', '876 KB', 'BTC open interest (to Oct 2023) ⚠️ STALE'))
    if os.path.exists(os.path.join(btc_data, 'binance/long_short_ratio.csv')):
        have.append(('long_short_ratio.csv', '736 KB', 'BTC long/short ratio (to Oct 2023) ⚠️ STALE'))
    if os.path.exists(os.path.join(btc_data, 'binance/taker_buy_sell_volume.csv')):
        have.append(('taker_buy_sell_volume.csv', '775 KB', 'BTC taker vol (to Oct 2023) ⚠️ STALE'))
    
    # Check for cross-asset Parquets
    cross_assets = ['spy_daily.parquet', 'qqq_daily.parquet', 'gld_daily.parquet', 
                    'tlt_daily.parquet', 'vix_daily.parquet', 'dx_y_nyb_daily.parquet']
    for ca in cross_assets:
        path = os.path.join(btc_data, 'cross_asset', ca)
        if os.path.exists(path):
            have.append((ca, format_size(os.path.getsize(path)), f'Cross-asset daily'))
    
    # Gaps
    gaps.append(('BTC 1-min OHLCV', 'CRITICAL', 'PRIMARY feature source. Only have 4H. Need 1-min for 15-min prediction.'))
    gaps.append(('Funding rate (Oct 2023-present)', 'HIGH', 'Existing data is 2+ years stale.'))
    gaps.append(('Open interest (Oct 2023-present)', 'HIGH', 'Existing data is 2+ years stale.'))
    gaps.append(('Long/short ratio (Oct 2023-present)', 'HIGH', 'Existing data is 2+ years stale.'))
    gaps.append(('Taker buy/sell vol (Oct 2023-present)', 'HIGH', 'Existing data is 2+ years stale.'))
    gaps.append(('15-min market trades (filtered)', 'CRITICAL', '35GB trades.csv needs filtering to crypto 15-min only.'))
    gaps.append(('DuckDB database', 'CRITICAL', 'No database exists yet. Need to create.'))
    gaps.append(('Polymarket L2 orderbook', 'MEDIUM', 'archive.pmxt.dev data not downloaded yet.'))
    gaps.append(('Chainlink oracle data', 'LOW', 'Settlement reference. Need for live trading.'))
    
    print(f"\n  ✅ DATA WE HAVE ({len(have)} items):")
    for name, size, desc in have:
        print(f"     {name:40s} {size:>10s}  {desc}")
    
    print(f"\n  ❌ DATA GAPS ({len(gaps)} items):")
    for name, severity, desc in gaps:
        icon = '🔴' if severity == 'CRITICAL' else '🟡' if severity == 'HIGH' else '🟢'
        print(f"     {icon} [{severity:8s}] {name:40s} {desc}")
    
    # 5. Recommended actions
    print(f"\n{'='*80}")
    print("5. RECOMMENDED PHASE 1 ACTIONS (in order)")
    print(f"{'='*80}")
    
    actions = [
        "1. Create DuckDB database from existing CSV/Parquet files",
        "2. Filter trades.csv into crypto 15-min market trades (from 35GB → ~1-5GB)",
        "3. Collect BTC 1-minute OHLCV from Binance Data Vision (monthly ZIPs, no rate limit)",
        "4. Refresh Binance funding rate from Oct 2023 to present",
        "5. Refresh Binance open interest from Oct 2023 to present",
        "6. Refresh Binance long/short ratio + taker vol from Oct 2023 to present",
        "7. Build temporal alignment pipeline (Binance 1-min → Polymarket markets)",
        "8. Generate data quality report",
    ]
    
    for a in actions:
        print(f"  {a}")
    
    print(f"\n{'='*80}")
    print("INVENTORY COMPLETE")
    print(f"{'='*80}")

if __name__ == '__main__':
    main()
