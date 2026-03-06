#!/usr/bin/env python3
"""Options Data Pipeline — VRP + Deribit Vol Surface

Step 1: Compute Variance Risk Premium (VRP) from existing data
  VRP = DVOL (implied vol) − Realized Vol (annualized 1H)
  VRP > 0: options expensive → vol likely to compress → mean-reversion stronger
  VRP < 0: options cheap → vol likely to expand

Step 2: Collect Deribit term structure + 25Δ skew (snapshot)
  - ATM IV for: 1W, 2W, 1M, 2M, 3M, 6M expirations
  - 25Δ put-call skew: put_iv_25d - call_iv_25d (directional bias)
  - IV vs 30-day realized vol (vol risk premium by tenor)

Step 3: Load into DuckDB + add to feature pipeline
"""

import urllib.request
import json
import time
import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta, timezone
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
DB_PATH   = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
RAW_DIR   = WORKSPACE / "polymarket-alpha" / "data" / "raw"
FEAT_DIR  = WORKSPACE / "polymarket-alpha" / "data" / "features"
REPORT_DIR = WORKSPACE / "polymarket-alpha" / "reports" / "options"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def fetch_json(url, timeout=10):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ================================================================
# STEP 1: VARIANCE RISK PREMIUM (existing data)
# ================================================================
def compute_vrp():
    """Compute VRP = annualized IV (DVOL) − annualized realized vol (RV 1H).
    
    VRP is a leading indicator:
    - Positive VRP (options expensive): vol will compress, momentum fades → mean-reversion dominates
    - Negative VRP (options cheap): fear/uncertainty, expect vol expansion
    """
    print("="*70)
    print("STEP 1: VARIANCE RISK PREMIUM COMPUTATION")
    print("="*70)
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    # Load DVOL (daily)
    dvol = con.execute("""
        SELECT 
            CAST(date AS DATE) as date,
            dvol_close as dvol_annualized
        FROM btc_dvol
        ORDER BY date
    """).fetchdf()
    
    # Load 1H realized vol from features (5-min sampled)
    # RV is already in per-period form → annualize: RV_ann = RV_1h * sqrt(365*24)
    rv = con.execute("""
        SELECT 
            CAST(ts AS DATE)              as date,
            AVG(rv_1h) * SQRT(365*24)    as rv_1h_annualized,
            AVG(rv_4h) * SQRT(365*6)     as rv_4h_annualized,
            AVG(gk_vol_1h) * SQRT(365*24) as gk_ann
        FROM btc_features_5m
        GROUP BY CAST(ts AS DATE)
        ORDER BY date
    """).fetchdf()
    
    con.close()
    
    print(f"  DVOL rows: {len(dvol):,} ({dvol['date'].min()} to {dvol['date'].max()})")
    print(f"  RV rows:   {len(rv):,} ({rv['date'].min()} to {rv['date'].max()})")
    
    # Merge on date
    merged = dvol.merge(rv, on='date', how='inner')
    
    # Compute VRP measures
    merged['vrp_1h']  = merged['dvol_annualized'] - merged['rv_1h_annualized']
    merged['vrp_4h']  = merged['dvol_annualized'] - merged['rv_4h_annualized']
    
    # Rolling z-score of VRP (normalized signal)
    for col in ['vrp_1h', 'vrp_4h']:
        merged[f'{col}_zscore'] = (
            (merged[col] - merged[col].rolling(30, min_periods=5).mean())
            / merged[col].rolling(30, min_periods=5).std().replace(0, np.nan)
        )
    
    # VRP regime (positive = options overpriced = sell vol / mean-revert)
    merged['vrp_regime'] = np.where(merged['vrp_1h'] > 0, 1, -1)
    merged['vrp_pctile'] = merged['vrp_1h'].rolling(60, min_periods=10).rank(pct=True)
    
    print(f"\n  VRP computed for {len(merged):,} days")
    print(f"  VRP stats: mean={merged['vrp_1h'].mean():.1f}, "
          f"std={merged['vrp_1h'].std():.1f}, "
          f"positive={( merged['vrp_1h'] > 0).mean():.1%}")
    print(f"  Interpretation: Options are 'expensive' {(merged['vrp_1h'] > 0).mean():.1%} of the time")
    
    # Save
    vrp_path = RAW_DIR / "btc_vrp_daily.csv"
    merged.to_csv(vrp_path, index=False)
    print(f"  Saved: {vrp_path.name}")
    
    return merged


# ================================================================
# STEP 2: DERIBIT TERM STRUCTURE + SKEW
# ================================================================
def collect_deribit_surface():
    """Collect Deribit options vol surface: ATM IV by expiry + 25Δ skew."""
    print("\n" + "="*70)
    print("STEP 2: DERIBIT TERM STRUCTURE + SKEW")
    print("="*70)
    
    now = datetime.now(timezone.utc)
    
    # Get all BTC option instruments with book summary (includes mark_iv)
    print("  Fetching BTC option book summaries...")
    data = fetch_json(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
        "?currency=BTC&kind=option"
    )
    instruments = data.get('result', [])
    print(f"  Raw instruments: {len(instruments):,}")
    
    # Get current spot price
    spot_data = fetch_json(
        "https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd"
    )
    spot_price = spot_data['result']['index_price']
    print(f"  BTC spot: ${spot_price:,.0f}")
    
    # Categorize instruments
    surface_rows = []
    
    for inst in instruments:
        name = inst['instrument_name']  # e.g. BTC-25DEC26-100000-C
        parts = name.split('-')
        if len(parts) != 4:
            continue
        
        _, expiry_str, strike_str, opt_type = parts
        
        try:
            strike = float(strike_str)
            mark_iv = inst.get('mark_iv', None)
            if mark_iv is None or mark_iv <= 0:
                continue
            
            # Parse expiry date
            try:
                expiry_dt = datetime.strptime(expiry_str, '%d%b%y').replace(tzinfo=timezone.utc)
            except ValueError:
                try:
                    expiry_dt = datetime.strptime(expiry_str, '%d%b%Y').replace(tzinfo=timezone.utc)
                except:
                    continue
            
            dte = (expiry_dt - now).days
            if dte < 0 or dte > 365:
                continue
            
            # Moneyness: log(K/S)
            moneyness = np.log(strike / spot_price)
            
            surface_rows.append({
                'instrument': name,
                'expiry': expiry_dt.strftime('%Y-%m-%d'),
                'dte': dte,
                'strike': strike,
                'opt_type': opt_type,
                'mark_iv': mark_iv,
                'moneyness': moneyness,
                'open_interest': inst.get('open_interest', 0),
                'volume': inst.get('volume', 0),
                'bid_iv': inst.get('bid_price', np.nan),
                'ask_iv': inst.get('ask_price', np.nan),
                'underlying_price': inst.get('underlying_price', spot_price),
                'timestamp': now.isoformat(),
            })
        except Exception:
            continue
    
    surface_df = pd.DataFrame(surface_rows)
    print(f"  Valid options parsed: {len(surface_df):,}")
    print(f"  DTE range: {surface_df['dte'].min()} to {surface_df['dte'].max()} days")
    
    # ── Term Structure: ATM IV by expiry ─────────────────────────────────────
    print("\n  ── TERM STRUCTURE (ATM IV by expiry) ──")
    
    # ATM = |moneyness| < 0.05 (within 5% of spot)
    atm = surface_df[np.abs(surface_df['moneyness']) < 0.05].copy()
    
    # Group by expiry, take mean IV of calls and puts
    term_structure = atm.groupby('expiry').agg(
        dte=('dte', 'mean'),
        atm_iv=('mark_iv', 'mean'),
        n_instruments=('instrument', 'count'),
        total_oi=('open_interest', 'sum'),
    ).reset_index().sort_values('dte')
    
    print(f"  {'Expiry':<14} {'DTE':>5} {'ATM IV':>9} {'N':>4} {'OI':>12}")
    print(f"  {'-'*50}")
    for _, row in term_structure.iterrows():
        print(f"  {row['expiry']:<14} {int(row['dte']):>5} {row['atm_iv']:>8.1f}% "
              f"{int(row['n_instruments']):>4} {int(row['total_oi']):>12,}")
    
    # Key term structure features
    ts_features = {}
    
    # Get specific tenor buckets
    tenor_buckets = {'1W': (3, 10), '2W': (10, 18), '1M': (25, 40), 
                     '2M': (50, 70), '3M': (80, 100)}
    for label, (lo, hi) in tenor_buckets.items():
        subset = term_structure[(term_structure['dte'] >= lo) & (term_structure['dte'] <= hi)]
        if len(subset) > 0:
            ts_features[f'atm_iv_{label}'] = subset['atm_iv'].mean()
        else:
            ts_features[f'atm_iv_{label}'] = np.nan
    
    # Term structure slope: forward vol (2M-3M) vs spot vol (1W-1M)
    near_iv = np.nanmean([ts_features.get('atm_iv_1W', np.nan),
                          ts_features.get('atm_iv_1M', np.nan)])
    far_iv  = np.nanmean([ts_features.get('atm_iv_2M', np.nan),
                          ts_features.get('atm_iv_3M', np.nan)])
    
    ts_features['iv_term_slope']    = far_iv - near_iv   # positive = contango, negative = backwardation
    ts_features['iv_term_slope_pct'] = (far_iv - near_iv) / near_iv if near_iv > 0 else np.nan
    ts_features['atm_iv_1W_3M_ratio'] = (ts_features.get('atm_iv_1W', np.nan) / 
                                          ts_features.get('atm_iv_3M', np.nan))
    
    print(f"\n  Term structure features:")
    for k, v in ts_features.items():
        print(f"    {k:<30} {v:.2f}" if not np.isnan(v) else f"    {k:<30} NaN")
    
    # ── 25Δ Skew by Expiry ───────────────────────────────────────────────────
    print("\n  ── 25Δ SKEW (Put IV − Call IV) ──")
    
    # 25Δ roughly corresponds to |moneyness| ≈ 0.15-0.25 for BTC options
    # We'll use moneyness buckets: calls at +0.10-0.25, puts at -0.25 to -0.10
    calls_otm = surface_df[
        (surface_df['opt_type'] == 'C') & 
        (surface_df['moneyness'] > 0.10) & (surface_df['moneyness'] < 0.30)
    ]
    puts_otm = surface_df[
        (surface_df['opt_type'] == 'P') & 
        (surface_df['moneyness'] < -0.10) & (surface_df['moneyness'] > -0.30)
    ]
    
    skew_features = {}
    for label, (lo, hi) in tenor_buckets.items():
        c_subset = calls_otm[(calls_otm['dte'] >= lo) & (calls_otm['dte'] <= hi)]
        p_subset = puts_otm[(puts_otm['dte'] >= lo) & (puts_otm['dte'] <= hi)]
        
        if len(c_subset) > 0 and len(p_subset) > 0:
            call_iv = c_subset['mark_iv'].mean()
            put_iv  = p_subset['mark_iv'].mean()
            skew    = put_iv - call_iv   # positive = puts more expensive (fear)
            skew_features[f'skew25d_{label}'] = skew
            print(f"    {label}: put_iv={put_iv:.1f}% call_iv={call_iv:.1f}% "
                  f"skew={skew:+.1f}% {'(fear)' if skew > 0 else '(greed)'}")
        else:
            skew_features[f'skew25d_{label}'] = np.nan
    
    # Skew term structure slope
    near_skew = np.nanmean([skew_features.get('skew25d_1W', np.nan),
                            skew_features.get('skew25d_1M', np.nan)])
    far_skew  = np.nanmean([skew_features.get('skew25d_2M', np.nan),
                            skew_features.get('skew25d_3M', np.nan)])
    skew_features['skew_term_slope'] = far_skew - near_skew
    
    # Put-call OI ratio
    total_put_oi  = surface_df[surface_df['opt_type'] == 'P']['open_interest'].sum()
    total_call_oi = surface_df[surface_df['opt_type'] == 'C']['open_interest'].sum()
    skew_features['put_call_oi_ratio'] = total_put_oi / max(total_call_oi, 1)
    print(f"    Put/Call OI ratio: {skew_features['put_call_oi_ratio']:.3f} "
          f"({'bearish' if skew_features['put_call_oi_ratio'] > 1 else 'bullish'})")
    
    # ── Combined surface snapshot ─────────────────────────────────────────────
    all_features = {
        'timestamp': now.isoformat(),
        'spot_price': spot_price,
        **ts_features,
        **skew_features,
    }
    
    # Save raw surface
    surface_path = RAW_DIR / "btc_options_surface_latest.csv"
    surface_df.to_csv(surface_path, index=False)
    
    # Save feature snapshot
    snapshot_path = RAW_DIR / "btc_options_features_snapshot.json"
    with open(snapshot_path, 'w') as f:
        json.dump({k: (float(v) if not isinstance(v, str) else v) 
                   for k, v in all_features.items()}, f, indent=2)
    
    print(f"\n  Saved: {surface_path.name}, {snapshot_path.name}")
    
    # Visualize surface
    _plot_surface(surface_df, term_structure, all_features, spot_price)
    
    return surface_df, term_structure, all_features


def _plot_surface(surface_df, term_structure, features, spot_price):
    """Visualize volatility surface."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Term structure plot
    ax = axes[0]
    ts_nonnan = term_structure[term_structure['atm_iv'] > 0]
    ax.plot(ts_nonnan['dte'], ts_nonnan['atm_iv'], 'o-', color='#3498db', markersize=6)
    ax.fill_between(ts_nonnan['dte'], ts_nonnan['atm_iv'], alpha=0.2, color='#3498db')
    ax.set_xlabel('Days to Expiry')
    ax.set_ylabel('ATM Implied Volatility (%)')
    ax.set_title('BTC Vol Term Structure (ATM IV)')
    ax.grid(alpha=0.3)
    
    slope = features.get('iv_term_slope', 0)
    shape = 'Contango' if slope > 0 else 'Backwardation'
    ax.annotate(f'{shape}\n(slope: {slope:+.1f}%)', xy=(0.05, 0.9),
                xycoords='axes fraction', fontsize=9,
                color='#2ecc71' if slope < 0 else '#e74c3c')
    
    # 2. Vol surface heat map (moneyness vs DTE)
    ax = axes[1]
    # Bin moneyness and DTE
    bins_mon = np.linspace(-0.5, 0.5, 15)
    bins_dte = [0, 7, 14, 30, 60, 90, 180, 365]
    
    surf_pivot = surface_df.copy()
    surf_pivot['mon_bin'] = pd.cut(surf_pivot['moneyness'], bins=bins_mon, labels=False)
    surf_pivot['dte_bin'] = pd.cut(surf_pivot['dte'], bins=bins_dte, labels=False)
    
    pivot = surf_pivot.groupby(['mon_bin', 'dte_bin'])['mark_iv'].mean().unstack()
    if not pivot.empty:
        im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn_r',
                       origin='lower', vmin=20, vmax=100)
        plt.colorbar(im, ax=ax, label='IV (%)')
        ax.set_xlabel('DTE Bucket')
        ax.set_ylabel('Moneyness Bucket')
        ax.set_title('Vol Surface (IV by Moneyness × DTE)')
    
    # 3. Skew by expiry
    ax = axes[2]
    skew_data = {k.replace('skew25d_', ''): v 
                 for k, v in features.items() 
                 if 'skew25d_' in k and 'term' not in k and not np.isnan(v)}
    if skew_data:
        labels = list(skew_data.keys())
        vals   = list(skew_data.values())
        colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in vals]
        ax.bar(labels, vals, color=colors)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_ylabel('25Δ Skew (Put IV − Call IV, %)')
        ax.set_title('BTC 25Δ Skew by Expiry\n(+ = fear/puts expensive)')
        ax.grid(alpha=0.3)
    
    plt.suptitle(f'BTC Options Surface — {datetime.now().strftime("%Y-%m-%d %H:%M")} UTC  '
                 f'Spot: ${spot_price:,.0f}', fontsize=11)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'btc_vol_surface.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: reports/options/btc_vol_surface.png")


# ================================================================
# STEP 3: ENRICH FEATURE DATASET + LOAD INTO DUCKDB
# ================================================================
def enrich_features_with_options(vrp_df, surface_features):
    """Add VRP and options features to market_targets_v2."""
    print("\n" + "="*70)
    print("STEP 3: ENRICH FEATURE DATASET")
    print("="*70)
    
    # Load v2 targets
    targets_path = FEAT_DIR / "market_targets_v2.parquet"
    if not targets_path.exists():
        targets_path = FEAT_DIR / "market_targets.parquet"
    
    targets = pd.read_parquet(str(targets_path))
    targets['close_time'] = pd.to_datetime(targets['close_time'], utc=True)
    targets['date'] = targets['close_time'].dt.date.astype(str)
    print(f"  Targets: {len(targets):,} rows")
    
    # Merge VRP (daily → join on date)
    vrp_day = vrp_df[['date', 'dvol_annualized', 'rv_1h_annualized',
                       'vrp_1h', 'vrp_4h', 'vrp_1h_zscore', 'vrp_pctile', 'vrp_regime']].copy()
    vrp_day['date'] = vrp_day['date'].astype(str)
    
    enriched = targets.merge(vrp_day.rename(columns={
        c: f'feat_{c}' for c in vrp_day.columns if c != 'date'
    }), on='date', how='left')
    
    # Add current options surface snapshot as constants (daily updated)
    snap_cols = {
        'feat_atm_iv_1W': surface_features.get('atm_iv_1W', np.nan),
        'feat_atm_iv_1M': surface_features.get('atm_iv_1M', np.nan),
        'feat_atm_iv_3M': surface_features.get('atm_iv_3M', np.nan),
        'feat_iv_term_slope': surface_features.get('iv_term_slope', np.nan),
        'feat_iv_term_slope_pct': surface_features.get('iv_term_slope_pct', np.nan),
        'feat_skew25d_1W': surface_features.get('skew25d_1W', np.nan),
        'feat_skew25d_1M': surface_features.get('skew25d_1M', np.nan),
        'feat_put_call_oi_ratio': surface_features.get('put_call_oi_ratio', np.nan),
    }
    for col, val in snap_cols.items():
        enriched[col] = val  # Today's snapshot for all rows (will be updated daily)
    
    # Report enrichment
    vrp_fill = enriched['feat_vrp_1h'].notna().mean()
    print(f"  VRP fill rate: {vrp_fill:.1%}")
    print(f"  New features added: {len(['feat_vrp_1h', 'feat_vrp_4h', 'feat_vrp_1h_zscore', 'feat_vrp_pctile'] + list(snap_cols.keys()))}")
    print(f"  Total features now: {len([c for c in enriched.columns if c.startswith('feat_')])}")
    
    # Save enriched dataset
    out_path = FEAT_DIR / "market_targets_v3.parquet"
    cols_to_drop = ['date']
    enriched.drop(columns=[c for c in cols_to_drop if c in enriched.columns]).to_parquet(
        str(out_path), index=False
    )
    print(f"  Saved: market_targets_v3.parquet ({len(enriched):,} rows)")
    
    # Load into DuckDB
    con = duckdb.connect(str(DB_PATH))
    
    # VRP table
    vrp_csv = RAW_DIR / "btc_vrp_daily.csv"
    con.execute(f"""
        CREATE OR REPLACE TABLE btc_vrp AS
        SELECT * FROM read_csv_auto('{vrp_csv}')
    """)
    cnt = con.execute("SELECT COUNT(*) FROM btc_vrp").fetchone()[0]
    print(f"  DuckDB btc_vrp: {cnt:,} rows")
    
    # Options surface feature table (single snapshot for now)
    con.execute("DROP TABLE IF EXISTS btc_options_surface_features")
    snap_df = pd.DataFrame([{
        'timestamp': datetime.now().isoformat(),
        **{k: float(v) if not np.isnan(v) else None 
           for k, v in surface_features.items() 
           if k not in ('timestamp', 'spot_price')}
    }])
    con.execute(f"CREATE OR REPLACE TABLE btc_options_surface_features AS SELECT * FROM snap_df")
    print(f"  DuckDB btc_options_surface_features: 1 snapshot row")
    
    con.close()
    
    return enriched


def quick_options_impact_check(enriched):
    """Quick logistic regression to see if options features improve accuracy."""
    print("\n" + "="*70)
    print("QUICK OPTIONS FEATURE IMPACT CHECK")
    print("="*70)
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    y = enriched['target_direction'].astype(int)
    tscv = TimeSeriesSplit(n_splits=5)
    scaler = StandardScaler()
    
    # Baseline features (Phase 2.5 best subset)
    base_feats = [c for c in enriched.columns if c.startswith('feat_') and
                  any(x in c for x in ['garch', 'rv_', 'rsi_', 'bb_pctb', 'keltner',
                                        'return_autocorr', 'return_zscore', 'yz_vol', 'gk_vol',
                                        'vol_of'])]
    
    # Options features
    opts_feats = [c for c in enriched.columns if c.startswith('feat_') and
                  any(x in c for x in ['vrp', 'atm_iv', 'iv_term', 'skew25d', 'put_call', 'dvol'])]
    
    print(f"  Base features: {len(base_feats)}")
    print(f"  Options features: {len(opts_feats)}")
    
    results = {}
    for name, feats in [('Base only', base_feats),
                         ('Options only', opts_feats),
                         ('Base + Options', base_feats + opts_feats)]:
        avail = [f for f in feats if f in enriched.columns]
        X = enriched[avail].replace([np.inf, -np.inf], np.nan).fillna(0)
        if X.empty or len(avail) == 0:
            print(f"  {name}: skipped (no features)")
            continue
        accs, aucs = [], []
        for tr_idx, te_idx in tscv.split(X):
            Xtr = scaler.fit_transform(X.iloc[tr_idx])
            Xte = scaler.transform(X.iloc[te_idx])
            model = LogisticRegression(max_iter=500, C=0.1)
            model.fit(Xtr, y.iloc[tr_idx])
            yp = model.predict(Xte)
            yprob = model.predict_proba(Xte)[:,1]
            accs.append(accuracy_score(y.iloc[te_idx], yp))
            try: aucs.append(roc_auc_score(y.iloc[te_idx], yprob))
            except: aucs.append(0.5)
        acc = np.mean(accs)
        auc = np.mean(aucs)
        results[name] = {'acc': acc, 'auc': auc}
        marker = '★' if name != 'Base only' and acc > results.get('Base only', {}).get('acc', 0) else ' '
        print(f"  {marker}{name:<22} acc={acc:.4f}  auc={auc:.4f}")
    
    return results


def main():
    print("="*70)
    print("OPTIONS DATA PIPELINE")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    # Step 1: VRP from existing data
    vrp_df = compute_vrp()
    
    # Step 2: Deribit surface
    surface_df, term_structure, surface_features = collect_deribit_surface()
    
    # Step 3: Enrich feature dataset
    enriched = enrich_features_with_options(vrp_df, surface_features)
    
    # Quick impact check
    quick_options_impact_check(enriched)
    
    print(f"\n{'='*70}")
    print("OPTIONS DATA PIPELINE COMPLETE ✅")
    print(f"  → market_targets_v3.parquet ready for Phase 4")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
