#!/usr/bin/env python3
"""collect_earlier_brackets.py — Pull earlier BTC bracket markets from Gamma API (Jul-Dec 2024)

Extends our 15-min bracket history from Feb 2025 back to ~Jul 2024.
Also collects daily Up/Down markets for Model B.
"""

import urllib.request, json, time, duckdb, pandas as pd, re
from pathlib import Path
from datetime import datetime, timezone

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH   = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"

GAMMA_BASE = "https://gamma-api.polymarket.com/markets"

def fetch_gamma_markets(offset=0, limit=500, tag_slug=None, before=None, after=None):
    url = f"{GAMMA_BASE}?limit={limit}&offset={offset}&order=end_date_asc"
    if tag_slug: url += f"&tag_slug={tag_slug}"
    if before:   url += f"&end_date_max={before}"
    if after:    url += f"&end_date_min={after}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())

def is_btc_bracket(question):
    q = question.lower()
    return (('bitcoin' in q or 'btc' in q) and 
            ('up or down' in q or 'higher or lower' in q or 
             'above or below' in q or 'will btc be' in q) and
            ('15' in q or '1 hour' in q or '1h' in q or 'daily' in q or 
             'today' in q or 'tomorrow' in q or ' on ' in q))

def is_btc_daily_direction(question):
    q = question.lower()
    return (('bitcoin' in q or 'btc' in q) and
            ('up or down' in q or 'higher or lower' in q) and
            ('on ' in q or 'today' in q))

def is_btc_15min(question):
    q = question.lower()
    return ('15-minute' in q or '15 minute' in q or '15min' in q or 
            ('15' in q and ('btc' in q or 'bitcoin' in q) and ('up or down' in q or 'up/down' in q)))

def parse_resolution_date(m):
    end = m.get('endDate') or m.get('end_date') or ''
    try:
        return pd.to_datetime(end).date()
    except:
        return None

def main():
    print("Fetching earlier BTC markets from Gamma API (Jul 2024 – Feb 2025)...")
    
    new_brackets = []
    new_daily    = []
    
    # Pull markets closed between Jul 2024 and Feb 2025
    after  = "2024-07-01T00:00:00Z"
    before = "2025-02-01T00:00:00Z"
    
    offset = 0
    limit  = 500
    total_fetched = 0
    
    while True:
        try:
            batch = fetch_gamma_markets(
                offset=offset, limit=limit,
                after=after, before=before
            )
        except Exception as e:
            print(f"  Error at offset {offset}: {e}")
            time.sleep(5)
            continue
        
        markets = batch if isinstance(batch, list) else []
        if not markets:
            break
        
        total_fetched += len(markets)
        
        for m in markets:
            q   = m.get('question', '')
            vol = float(m.get('volume', 0) or 0)
            mid = m.get('id') or m.get('market_id', '')
            slug = m.get('slug') or m.get('market_slug', '')
            end  = m.get('endDate') or m.get('end_date', '')
            t1   = m.get('outcomePrices', [None, None])[0] if 'outcomePrices' in m else None
            
            row = {
                'market_id': mid, 'question': q, 'market_slug': slug,
                'volume': vol, 'closedTime': end,
                'token1': t1,
            }
            
            if is_btc_15min(q):
                new_brackets.append(row)
            elif is_btc_daily_direction(q):
                new_daily.append(row)
        
        print(f"  offset={offset}: fetched {len(markets)}, total={total_fetched}, "
              f"brackets={len(new_brackets)}, daily={len(new_daily)}")
        
        if len(markets) < limit:
            break
        offset += limit
        time.sleep(0.3)
    
    print(f"\nResults: {len(new_brackets)} new 15-min brackets, {len(new_daily)} new daily direction markets")
    
    if not new_brackets and not new_daily:
        print("  No new data found in date range. Trying broader BTC search...")
        
        # Try searching by 'bitcoin' keyword without date filter
        for kw_offset in range(0, 5000, 500):
            try:
                batch = fetch_gamma_markets(offset=kw_offset, limit=500, after=after, before=before)
                markets = batch if isinstance(batch, list) else []
                if not markets: break
                
                for m in markets:
                    q = m.get('question', '')
                    if 'bitcoin' not in q.lower() and 'btc' not in q.lower():
                        continue
                    vol = float(m.get('volume', 0) or 0)
                    row = {'market_id': m.get('id'), 'question': q,
                           'market_slug': m.get('slug', ''), 'volume': vol,
                           'closedTime': m.get('endDate', ''), 'token1': None}
                    if is_btc_15min(q):
                        new_brackets.append(row)
                    elif is_btc_daily_direction(q):
                        new_daily.append(row)
                
                time.sleep(0.3)
            except Exception as e:
                print(f"  Error: {e}")
                break
    
    con = duckdb.connect(str(DB_PATH))
    
    if new_brackets:
        df_br = pd.DataFrame(new_brackets)
        # Append to btc_bracket_markets if new
        existing_ids = set(con.execute("SELECT condition_id FROM btc_bracket_markets").fetchdf()['condition_id'].tolist())
        new_df = df_br[~df_br['market_id'].astype(str).isin(existing_ids)]
        if len(new_df) > 0:
            print(f"  Inserting {len(new_df)} new bracket markets")
            # We only have partial data from Gamma; store separately
            con.execute("CREATE TABLE IF NOT EXISTS btc_brackets_extended AS SELECT * FROM new_df LIMIT 0")
            con.execute("INSERT INTO btc_brackets_extended SELECT * FROM new_df")
        print(f"  btc_brackets_extended: {len(new_df)} rows")
    
    if new_daily:
        df_daily = pd.DataFrame(new_daily)
        con.execute("CREATE OR REPLACE TABLE btc_daily_direction_extended AS SELECT * FROM df_daily")
        print(f"  btc_daily_direction_extended: {len(df_daily)} rows")
    
    con.close()
    return new_brackets, new_daily

if __name__ == '__main__':
    main()
