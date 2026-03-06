#!/usr/bin/env python3
"""Model D: Range — 'Bitcoin between $X and $Y on [date]?'

Double-barrier digital option: P(lower < BTC < upper at settlement).
Decomposes into: P(BTC < upper) - P(BTC < lower), each modeled separately.

Gate criteria: Brier < 0.22, AUC > 0.60
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from datetime import datetime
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


def load_data():
    """Load range targets with vol features."""
    import duckdb
    
    targets = pd.read_parquet(FEAT_DIR / "targets_range.parquet")
    targets['close_time'] = pd.to_datetime(targets['close_time'], utc=True)
    targets['date'] = targets['close_time'].dt.date
    print(f"  Targets: {len(targets):,} rows")
    print(f"  In-range rate: {targets['target_in_range'].mean():.1%}")
    
    # Load daily vol features
    con = duckdb.connect(str(DB_PATH), read_only=True)
    daily = con.execute("SELECT * FROM btc_ohlcv_daily ORDER BY date").fetchdf()
    con.close()
    
    daily['date_shifted'] = (pd.to_datetime(daily['date']) + pd.Timedelta(days=1)).dt.date
    vol_cols = ['return_1d', 'return_5d', 'return_20d', 'hl_range_1d',
                'rv_5d', 'rv_20d', 'rv_60d', 'volume_ratio', 'taker_buy_ratio_1d']
    feat_df = daily[['date_shifted'] + vol_cols].rename(columns={'date_shifted': 'date'})
    
    merged = targets.merge(feat_df, on='date', how='inner')
    merged = merged.sort_values('close_time').reset_index(drop=True)
    
    # Range-specific features
    merged['abs_center_mono'] = merged['center_moneyness'].abs()
    merged['range_width_norm'] = merged['range_width_pct'] / merged['rv_5d'].replace(0, np.nan)
    
    for rv_col in ['rv_5d', 'rv_20d']:
        if rv_col in merged.columns:
            rv = merged[rv_col].replace(0, np.nan)
            merged[f'center_mono_div_{rv_col}'] = merged['center_moneyness'] / rv
            merged[f'range_width_div_{rv_col}'] = merged['range_width_pct'] / rv
    
    feat_cols = ['center_moneyness', 'lower_moneyness', 'upper_moneyness',
                 'range_width_pct', 'abs_center_mono', 'range_width_norm'] + vol_cols + \
                [c for c in merged.columns if c.startswith('center_mono_div_') or c.startswith('range_width_div_')]
    feat_cols = [c for c in feat_cols if c in merged.columns]
    
    print(f"  Merged: {len(merged):,} markets, {len(feat_cols)} features")
    return merged, feat_cols


def train_model_d(df, feat_cols):
    """Walk-forward LightGBM + Logistic Regression for range prediction."""
    print("\n" + "="*70)
    print("MODEL D: RANGE (Double-Barrier Digital)")
    print("="*70)
    
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df['target_in_range'].values
    
    tscv = TimeSeriesSplit(n_splits=5)
    lr_preds = np.full(len(df), 0.5)
    lgb_preds = np.full(len(df), 0.5)
    fold_results = []
    
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'n_estimators': 200,
        'learning_rate': 0.03, 'num_leaves': 15, 'min_child_samples': 15,
        'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_alpha': 0.5, 'reg_lambda': 2.0,
        'n_jobs': -1, 'verbose': -1, 'random_state': 42,
        'is_unbalance': True,  # Handle class imbalance (only 11% in-range)
    }
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        # LR
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        lr = LogisticRegression(max_iter=500, C=1.0, class_weight='balanced')
        lr.fit(X_tr_s, y_tr)
        lr_preds[te_idx] = lr.predict_proba(X_te_s)[:, 1]
        
        # LGB — early stopping on held-out VALIDATION set (not test set)
        val_split = int(len(X_tr) * 0.7)
        X_ptrain, X_val_es = X_tr[:val_split], X_tr[val_split:]
        y_ptrain, y_val_es = y_tr[:val_split], y_tr[val_split:]
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_ptrain, y_ptrain, eval_set=[(X_val_es, y_val_es)],
                  callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
        lgb_preds[te_idx] = model.predict_proba(X_te)[:, 1]
        
        lr_brier = brier_score_loss(y_te, lr_preds[te_idx])
        lgb_brier = brier_score_loss(y_te, lgb_preds[te_idx])
        lr_auc  = roc_auc_score(y_te, lr_preds[te_idx]) if y_te.sum() > 0 and y_te.sum() < len(y_te) else 0.5
        lgb_auc = roc_auc_score(y_te, lgb_preds[te_idx]) if y_te.sum() > 0 and y_te.sum() < len(y_te) else 0.5
        
        fold_results.append({
            'fold': fold+1, 'lr_brier': lr_brier, 'lgb_brier': lgb_brier,
            'lr_auc': lr_auc, 'lgb_auc': lgb_auc,
        })
        print(f"  Fold {fold+1}: LR brier={lr_brier:.4f} auc={lr_auc:.4f}  |  "
              f"LGB brier={lgb_brier:.4f} auc={lgb_auc:.4f}")
    
    naive_brier = brier_score_loss(y, np.full(len(y), y.mean()))
    
    fi = pd.DataFrame({
        'feature': feat_cols,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    
    return lr_preds, lgb_preds, fold_results, fi, naive_brier


def honest_eval(df, lgb_preds):
    """Step 3: Evaluate Model D vs actual Polymarket trade prices."""
    prices_path = FEAT_DIR / "market_prices.parquet"
    if not prices_path.exists():
        print("\n  ⚠️  market_prices.parquet not found — run import_market_trades.py first")
        return None

    market_prices = pd.read_parquet(str(prices_path))
    market_prices = market_prices[market_prices['market_type'] == 'range']

    merged = df[['question']].copy()
    merged['model_prob'] = lgb_preds
    merged['actual_outcome'] = df['target_in_range'].values
    merged = merged.merge(market_prices[['question', 'vwap_yes']], on='question', how='left')

    result = run_honest_backtest(
        model_probs=merged['model_prob'].values,
        market_prices=merged['vwap_yes'].values,
        actual_outcomes=merged['actual_outcome'].values,
        close_times=df.get('close_time'),
        model_name="Model D (Range)",
    )
    return result


def main():
    print("="*70)
    print("MODEL D: RANGE — Double-Barrier Digital")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    df, feat_cols = load_data()
    lr_preds, lgb_preds, fold_results, fi, naive_brier = train_model_d(df, feat_cols)
    
    mean_lr_brier  = np.mean([r['lr_brier']  for r in fold_results])
    mean_lgb_brier = np.mean([r['lgb_brier'] for r in fold_results])
    mean_lr_auc    = np.mean([r['lr_auc']    for r in fold_results])
    mean_lgb_auc   = np.mean([r['lgb_auc']   for r in fold_results])
    
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  LogReg   — Mean Brier: {mean_lr_brier:.4f}, Mean AUC: {mean_lr_auc:.4f}")
    print(f"  LightGBM — Mean Brier: {mean_lgb_brier:.4f}, Mean AUC: {mean_lgb_auc:.4f}")
    print(f"  Naive baseline Brier:  {naive_brier:.4f}")
    
    print(f"\n  Top 5 features:")
    for _, row in fi.head(5).iterrows():
        print(f"    {row['feature']:35s}  {row['importance']:4.0f}")
    
    best_brier = min(mean_lr_brier, mean_lgb_brier)
    best_auc   = max(mean_lr_auc, mean_lgb_auc)
    
    gate_brier = best_brier < 0.22
    gate_auc   = best_auc > 0.60
    
    print(f"\n  {'='*50}")
    print(f"  GATE CHECK — Model D (Range)")
    print(f"  Brier < 0.22: {best_brier:.4f} {'✅' if gate_brier else '❌'}")
    print(f"  AUC > 0.60:   {best_auc:.4f} {'✅' if gate_auc else '❌'}")
    print(f"  vs Naive:     {best_brier:.4f} vs {naive_brier:.4f} ({'✅ Better' if best_brier < naive_brier else '❌ Worse'})")
    print(f"  Result: {'PASS ✅' if gate_brier and gate_auc else 'FAIL ❌'}")
    print(f"  {'='*50}")
    
    # Honest market-price validation
    honest = honest_eval(df, lgb_preds)

    results = {
        'model': 'D_range',
        'timestamp': datetime.now().isoformat(),
        'n_markets': len(df),
        'mean_lr_brier': mean_lr_brier, 'mean_lgb_brier': mean_lgb_brier,
        'mean_lr_auc': mean_lr_auc, 'mean_lgb_auc': mean_lgb_auc,
        'naive_brier': naive_brier,
        'fold_results': fold_results,
        'top_features': fi.head(10).to_dict('records'),
        'honest_validation': honest,
    }
    with open(MODEL_DIR / "model_d_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: data/models/model_d_results.json")

    return results


if __name__ == '__main__':
    main()
