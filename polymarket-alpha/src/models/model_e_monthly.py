#!/usr/bin/env python3
"""Model E: Monthly Target — 'Will BTC reach $X by [month]?'

Path-dependent no-touch option pricing.
P(max(S_t) > K for t in [0,T]) using HAR-RV vol forecast + Black-Scholes barrier model.

Gate criteria: Brier < 0.20, AUC > 0.62
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from datetime import datetime
from scipy.stats import norm
import json, warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from backtesting.honest_validation import run_honest_backtest

WORKSPACE  = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEAT_DIR   = WORKSPACE / "polymarket-alpha" / "data" / "features"
DB_PATH    = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
MODEL_DIR  = WORKSPACE / "polymarket-alpha" / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def bs_touch_prob(spot, strike, vol_annual, dte_days, r=0.0):
    """Black-Scholes probability of touching a barrier before expiry.
    
    For upside barrier (strike > spot):
        P(touch) = N(d1) + (K/S)^(2μ/σ²) * N(d2)
    where μ = r - σ²/2
    
    Simplified: P(max(S_t) >= K) for geometric Brownian motion
    """
    if dte_days <= 0 or vol_annual <= 0 or spot <= 0 or strike <= 0:
        return 0.5
    
    T = dte_days / 365.0
    sigma = vol_annual
    m = np.log(strike / spot)  # log-moneyness
    
    if abs(m) < 1e-10:
        return 0.99  # already at strike
    
    sqrt_T = np.sqrt(T)
    
    if strike > spot:  # Upside barrier
        d1 = (-m + (r + sigma**2/2) * T) / (sigma * sqrt_T)
        d2 = (-m + (r - sigma**2/2) * T) / (sigma * sqrt_T)
        lam = 2 * (r - sigma**2/2) / sigma**2 if sigma > 0 else 0
        p_touch = norm.cdf(d1) + np.exp(2 * lam * m) * norm.cdf(d2 - 2 * m / (sigma * sqrt_T))
    else:  # Downside barrier
        m = np.log(spot / strike)  # flip for downside
        d1 = (m + (r + sigma**2/2) * T) / (sigma * sqrt_T)
        d2 = (m + (r - sigma**2/2) * T) / (sigma * sqrt_T)
        lam = 2 * (r - sigma**2/2) / sigma**2 if sigma > 0 else 0
        p_touch = norm.cdf(-d1) + np.exp(-2 * lam * m) * norm.cdf(-d2 + 2 * m / (sigma * sqrt_T))
    
    return np.clip(p_touch, 0.01, 0.99)


def load_data():
    """Load monthly targets with vol features from nearest daily OHLCV."""
    import duckdb
    
    targets = pd.read_parquet(FEAT_DIR / "targets_monthly.parquet")
    targets['created_at'] = pd.to_datetime(targets['created_at'], utc=True)
    targets['close_time'] = pd.to_datetime(targets['close_time'], utc=True)
    targets['date'] = targets['created_at'].dt.date
    print(f"  Targets: {len(targets):,} rows")
    print(f"  Touch rate: {targets['target_touched'].mean():.1%}")
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    daily = con.execute("SELECT * FROM btc_ohlcv_daily ORDER BY date").fetchdf()
    con.close()
    
    daily['date_key'] = daily['date']
    vol_cols = ['return_1d', 'return_5d', 'return_20d', 'hl_range_1d',
                'rv_5d', 'rv_20d', 'rv_60d', 'volume_ratio', 'taker_buy_ratio_1d']
    feat_df = daily[['date_key', 'close'] + vol_cols].copy()
    feat_df = feat_df.rename(columns={'date_key': 'date', 'close': 'daily_close'})
    
    # merge_asof for nearest date alignment
    targets_sorted = targets.sort_values('date').copy()
    targets_sorted['date_dt'] = pd.to_datetime(targets_sorted['date']).astype('datetime64[ns]')
    feat_df['date_dt'] = pd.to_datetime(feat_df['date']).astype('datetime64[ns]')
    
    merged = pd.merge_asof(
        targets_sorted.sort_values('date_dt'),
        feat_df.sort_values('date_dt'),
        on='date_dt', direction='backward', suffixes=('', '_feat')
    )
    merged = merged.sort_values('created_at').reset_index(drop=True)
    
    # Annualize rv_20d for BS model
    merged['vol_annual'] = merged['rv_20d'] * np.sqrt(365)
    merged['vol_annual_5d'] = merged['rv_5d'] * np.sqrt(365)
    
    # BS touch probability
    merged['bs_touch_prob'] = merged.apply(
        lambda r: bs_touch_prob(r['spot_at_creation'], r['strike'], 
                               r['vol_annual'] if not np.isnan(r['vol_annual']) else 0.5,
                               r['dte']),
        axis=1
    )
    merged['bs_touch_prob_5d'] = merged.apply(
        lambda r: bs_touch_prob(r['spot_at_creation'], r['strike'],
                               r['vol_annual_5d'] if not np.isnan(r['vol_annual_5d']) else 0.5,
                               r['dte']),
        axis=1
    )
    
    # Additional features
    merged['log_dte'] = np.log1p(merged['dte'])
    merged['sqrt_dte'] = np.sqrt(merged['dte'])
    merged['is_upside'] = (merged['direction'] == 'up').astype(int)
    merged['abs_moneyness'] = merged['moneyness'].abs()
    
    feat_cols = ['moneyness', 'abs_moneyness', 'dte', 'log_dte', 'sqrt_dte',
                 'is_upside', 'vol_annual', 'vol_annual_5d',
                 'bs_touch_prob', 'bs_touch_prob_5d'] + vol_cols
    feat_cols = [c for c in feat_cols if c in merged.columns]
    
    print(f"  Merged: {len(merged):,} markets, {len(feat_cols)} features")
    return merged, feat_cols


def train_model_e(df, feat_cols):
    """Walk-forward model for monthly touch prediction."""
    print("\n" + "="*70)
    print("MODEL E: MONTHLY TARGET (No-Touch Option)")
    print("="*70)
    
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df['target_touched'].values
    
    # BS baseline
    bs_preds = df['bs_touch_prob'].values
    bs_brier = brier_score_loss(y, np.clip(bs_preds, 0.01, 0.99))
    bs_auc = roc_auc_score(y, bs_preds) if y.sum() > 0 and y.sum() < len(y) else 0.5
    print(f"  BS baseline: Brier={bs_brier:.4f}, AUC={bs_auc:.4f}")
    
    # With only 317 samples, use 3-fold CV
    n_splits = 3
    tscv = TimeSeriesSplit(n_splits=n_splits)
    lr_preds = np.full(len(df), 0.5)
    lgb_preds = np.full(len(df), 0.5)
    fold_results = []
    
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'n_estimators': 150,
        'learning_rate': 0.05, 'num_leaves': 7, 'min_child_samples': 10,
        'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_alpha': 1.0, 'reg_lambda': 3.0,
        'n_jobs': -1, 'verbose': -1, 'random_state': 42,
    }
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        if y_te.sum() == 0 or y_te.sum() == len(y_te):
            print(f"  Fold {fold+1}: SKIPPED (degenerate)")
            continue
        
        # LR
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        lr = LogisticRegression(max_iter=500, C=0.5, class_weight='balanced')
        lr.fit(X_tr_s, y_tr)
        lr_preds[te_idx] = lr.predict_proba(X_te_s)[:, 1]
        
        # LGB — early stopping on held-out VALIDATION set (not test set)
        val_split = int(len(X_tr) * 0.7)
        X_ptrain, X_val_es = X_tr[:val_split], X_tr[val_split:]
        y_ptrain, y_val_es = y_tr[:val_split], y_tr[val_split:]
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_ptrain, y_ptrain, eval_set=[(X_val_es, y_val_es)],
                  callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])
        lgb_preds[te_idx] = model.predict_proba(X_te)[:, 1]
        
        lr_brier  = brier_score_loss(y_te, lr_preds[te_idx])
        lgb_brier = brier_score_loss(y_te, lgb_preds[te_idx])
        lr_auc    = roc_auc_score(y_te, lr_preds[te_idx])
        lgb_auc   = roc_auc_score(y_te, lgb_preds[te_idx])
        bs_fold   = brier_score_loss(y_te, np.clip(bs_preds[te_idx], 0.01, 0.99))
        
        fold_results.append({
            'fold': fold+1, 'lr_brier': lr_brier, 'lgb_brier': lgb_brier,
            'lr_auc': lr_auc, 'lgb_auc': lgb_auc, 'bs_brier': bs_fold,
        })
        print(f"  Fold {fold+1}: LR brier={lr_brier:.4f} auc={lr_auc:.4f}  |  "
              f"LGB brier={lgb_brier:.4f} auc={lgb_auc:.4f}  |  BS brier={bs_fold:.4f}")
    
    naive_brier = brier_score_loss(y, np.full(len(y), y.mean()))
    
    fi = pd.DataFrame({
        'feature': feat_cols,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    
    return lr_preds, lgb_preds, fold_results, fi, naive_brier, bs_brier


def honest_eval(df, lgb_preds):
    """Step 3: Evaluate Model E vs actual Polymarket trade prices."""
    prices_path = FEAT_DIR / "market_prices.parquet"
    if not prices_path.exists():
        print("\n  ⚠️  market_prices.parquet not found — run import_market_trades.py first")
        return None

    market_prices = pd.read_parquet(str(prices_path))
    market_prices = market_prices[market_prices['market_type'] == 'monthly']

    merged = df[['question']].copy()
    merged['model_prob'] = lgb_preds
    merged['actual_outcome'] = df['target_touched'].values
    merged = merged.merge(market_prices[['question', 'vwap_yes']], on='question', how='left')

    result = run_honest_backtest(
        model_probs=merged['model_prob'].values,
        market_prices=merged['vwap_yes'].values,
        actual_outcomes=merged['actual_outcome'].values,
        close_times=df.get('close_time'),
        model_name="Model E (Monthly)",
    )
    if result:
        print(f"\n  Note: Only {len(df)} monthly markets — thin sample, interpret cautiously")
    return result


def main():
    print("="*70)
    print("MODEL E: MONTHLY TARGET — No-Touch Option")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    df, feat_cols = load_data()
    lr_preds, lgb_preds, fold_results, fi, naive_brier, bs_brier = train_model_e(df, feat_cols)
    
    if not fold_results:
        print("\n  ❌ All folds degenerate — insufficient data for walk-forward.")
        return None
    
    mean_lr_brier  = np.mean([r['lr_brier']  for r in fold_results])
    mean_lgb_brier = np.mean([r['lgb_brier'] for r in fold_results])
    mean_lr_auc    = np.mean([r['lr_auc']    for r in fold_results])
    mean_lgb_auc   = np.mean([r['lgb_auc']   for r in fold_results])
    mean_bs_brier  = np.mean([r['bs_brier']  for r in fold_results])
    
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  LogReg   — Mean Brier: {mean_lr_brier:.4f}, Mean AUC: {mean_lr_auc:.4f}")
    print(f"  LightGBM — Mean Brier: {mean_lgb_brier:.4f}, Mean AUC: {mean_lgb_auc:.4f}")
    print(f"  BS model — Mean Brier: {mean_bs_brier:.4f}")
    print(f"  Naive baseline Brier:  {naive_brier:.4f}")
    
    print(f"\n  Top 5 features:")
    for _, row in fi.head(5).iterrows():
        print(f"    {row['feature']:35s}  {row['importance']:4.0f}")
    
    best_brier = min(mean_lr_brier, mean_lgb_brier)
    best_auc   = max(mean_lr_auc, mean_lgb_auc)
    
    gate_brier = best_brier < 0.20
    gate_auc   = best_auc > 0.62
    
    print(f"\n  {'='*50}")
    print(f"  GATE CHECK — Model E (Monthly Target)")
    print(f"  Brier < 0.20: {best_brier:.4f} {'✅' if gate_brier else '❌'}")
    print(f"  AUC > 0.62:   {best_auc:.4f} {'✅' if gate_auc else '❌'}")
    print(f"  vs BS model:  {best_brier:.4f} vs {mean_bs_brier:.4f} ({'✅ Better' if best_brier < mean_bs_brier else '❌ Worse'})")
    print(f"  vs Naive:     {best_brier:.4f} vs {naive_brier:.4f} ({'✅ Better' if best_brier < naive_brier else '❌ Worse'})")
    print(f"  Result: {'PASS ✅' if gate_brier and gate_auc else 'FAIL ❌'}")
    print(f"  ⚠️  Note: Only {len(df)} markets — thin sample, interpret cautiously")
    print(f"  {'='*50}")
    
    # Honest market-price validation
    honest = honest_eval(df, lgb_preds)

    results = {
        'model': 'E_monthly_target',
        'timestamp': datetime.now().isoformat(),
        'n_markets': len(df),
        'mean_lr_brier': mean_lr_brier, 'mean_lgb_brier': mean_lgb_brier,
        'mean_lr_auc': mean_lr_auc, 'mean_lgb_auc': mean_lgb_auc,
        'mean_bs_brier': mean_bs_brier, 'naive_brier': naive_brier,
        'fold_results': fold_results,
        'top_features': fi.head(10).to_dict('records'),
        'honest_validation': honest,
    }
    with open(MODEL_DIR / "model_e_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: data/models/model_e_results.json")

    return results


if __name__ == '__main__':
    main()
