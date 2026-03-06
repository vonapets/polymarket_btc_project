#!/usr/bin/env python3
"""Model B: Daily Direction — 'Bitcoin Up or Down on [date]?'

Walk-forward LightGBM + Logistic Regression on daily features.
Uses btc_ohlcv_daily features joined to daily direction targets.

Gate criteria: Accuracy > 54%, AUC > 0.56
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import json, warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss

WORKSPACE  = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEAT_DIR   = WORKSPACE / "polymarket-alpha" / "data" / "features"
DB_PATH    = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
REPORT_DIR = WORKSPACE / "polymarket-alpha" / "reports" / "models"
MODEL_DIR  = WORKSPACE / "polymarket-alpha" / "data" / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Features from btc_ohlcv_daily
DAILY_FEATURES = [
    'return_1d', 'return_5d', 'return_20d',
    'hl_range_1d', 'volume_ratio', 'taker_buy_ratio_1d',
    'rv_5d', 'rv_20d', 'rv_60d',
    'dow', 'is_weekend', 'is_monday', 'is_friday',
]

# Additional engineered features
ENGINEERED_FEATURES = [
    'rsi_14', 'rsi_28',
    'bb_pctb_20',
    'return_zscore_20',
    'vol_regime',  # rv_5d / rv_60d
    'momentum_5_20',  # return_5d - return_20d
    'funding_rate_daily',
]


def compute_rsi(close, window):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def load_data():
    """Load daily direction targets aligned with daily OHLCV features."""
    import duckdb
    
    # Load targets
    targets = pd.read_parquet(FEAT_DIR / "targets_daily_direction.parquet")
    targets['close_time'] = pd.to_datetime(targets['close_time'], utc=True)
    targets['date'] = targets['close_time'].dt.date
    print(f"  Targets: {len(targets):,} rows")
    
    # Load daily OHLCV
    con = duckdb.connect(str(DB_PATH), read_only=True)
    daily = con.execute("SELECT * FROM btc_ohlcv_daily ORDER BY date").fetchdf()
    
    # Load funding rate (daily avg)
    try:
        funding = con.execute("""
            SELECT DATE_TRUNC('day', epoch_ms(timestamp)) AS date,
                   AVG(funding_rate) AS funding_rate_daily
            FROM btc_funding_rate
            GROUP BY 1 ORDER BY 1
        """).fetchdf()
        funding['date'] = pd.to_datetime(funding['date']).dt.date
    except:
        funding = pd.DataFrame(columns=['date', 'funding_rate_daily'])
    con.close()
    
    # Engineer features
    daily['rsi_14'] = compute_rsi(daily['close'], 14)
    daily['rsi_28'] = compute_rsi(daily['close'], 28)
    
    sma20 = daily['close'].rolling(20, min_periods=10).mean()
    std20 = daily['close'].rolling(20, min_periods=10).std()
    daily['bb_pctb_20'] = (daily['close'] - (sma20 - 2*std20)) / (4*std20).replace(0, np.nan)
    
    daily['return_zscore_20'] = daily['return_1d'] / daily['return_1d'].rolling(20, min_periods=5).std().replace(0, np.nan)
    daily['vol_regime'] = daily['rv_5d'] / daily['rv_60d'].replace(0, np.nan)
    daily['momentum_5_20'] = daily['return_5d'] - daily['return_20d']
    
    # Merge funding
    daily['date_key'] = pd.to_datetime(daily['date'])
    if len(funding) > 0:
        funding['date_key'] = pd.to_datetime(funding['date'])
        daily = daily.merge(funding[['date_key', 'funding_rate_daily']], on='date_key', how='left')
    else:
        daily['funding_rate_daily'] = 0
    
    # Prepare for merge: shift features by 1 day to avoid lookahead
    # We predict "BTC Up today?" using yesterday's features
    all_feat_cols = DAILY_FEATURES + [c for c in ENGINEERED_FEATURES if c in daily.columns]
    feat_df = daily[['date'] + all_feat_cols].copy()
    feat_df['date'] = pd.to_datetime(feat_df['date']) + pd.Timedelta(days=1)
    feat_df['date'] = feat_df['date'].dt.date
    
    # Multiple targets per day (many markets resolve on same day)
    # We group by day, take majority vote for direction target per day
    targets_daily = targets.groupby('date').agg({
        'target_direction': 'mean',  # fraction of Up markets
        'target_return': 'mean',
        'market_id': 'count',
        'volume': 'sum',
    }).rename(columns={'market_id': 'n_markets'}).reset_index()
    
    # Binary: majority direction
    targets_daily['target'] = (targets_daily['target_direction'] > 0.5).astype(int)
    
    # Merge features to targets
    merged = targets_daily.merge(feat_df, on='date', how='inner')
    merged = merged.sort_values('date').reset_index(drop=True)
    
    feat_cols = [c for c in all_feat_cols if c in merged.columns]
    print(f"  Merged: {len(merged):,} trading days, {len(feat_cols)} features")
    print(f"  Date range: {merged['date'].min()} to {merged['date'].max()}")
    print(f"  Up rate: {merged['target'].mean():.1%}")
    
    return merged, feat_cols


def prep_xy(df, feat_cols):
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y = df['target'].values
    return X, y


def train_model_b(df, feat_cols):
    """Walk-forward LightGBM for daily direction."""
    print("\n" + "="*70)
    print("MODEL B: DAILY DIRECTION — Walk-Forward LightGBM")
    print("="*70)
    
    X, y = prep_xy(df, feat_cols)
    
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'n_estimators': 300,
        'learning_rate': 0.03, 'num_leaves': 15, 'min_child_samples': 20,
        'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_alpha': 0.5, 'reg_lambda': 2.0,
        'n_jobs': -1, 'verbose': -1, 'random_state': 42,
    }
    
    tscv = TimeSeriesSplit(n_splits=5)
    lgb_preds = np.full(len(df), 0.5)
    lr_preds = np.full(len(df), 0.5)
    fold_results = []
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        # LightGBM
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)],
                  callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
        lgb_preds[te_idx] = model.predict_proba(X_te)[:, 1]
        
        # Logistic regression baseline
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        lr = LogisticRegression(max_iter=500, C=0.5)
        lr.fit(X_tr_s, y_tr)
        lr_preds[te_idx] = lr.predict_proba(X_te_s)[:, 1]
        
        lgb_acc = accuracy_score(y_te, (lgb_preds[te_idx] > 0.5).astype(int))
        lr_acc  = accuracy_score(y_te, (lr_preds[te_idx] > 0.5).astype(int))
        lgb_auc = roc_auc_score(y_te, lgb_preds[te_idx])
        lr_auc  = roc_auc_score(y_te, lr_preds[te_idx])
        
        fold_results.append({
            'fold': fold+1, 'lgb_acc': lgb_acc, 'lr_acc': lr_acc,
            'lgb_auc': lgb_auc, 'lr_auc': lr_auc
        })
        print(f"  Fold {fold+1}: LGB acc={lgb_acc:.4f} auc={lgb_auc:.4f}  |  LR acc={lr_acc:.4f} auc={lr_auc:.4f}")
    
    # Feature importance from last fold
    fi = pd.DataFrame({
        'feature': feat_cols,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    
    return lgb_preds, lr_preds, fold_results, fi


def sharpe_analysis(df, preds, model_name):
    """Compute strategy Sharpe with confidence thresholds."""
    y = df['target'].values
    returns = df['target_return'].fillna(0).values
    
    test_start = int(len(df) * 0.4)
    p_test = preds[test_start:]
    y_test = y[test_start:]
    r_test = returns[test_start:]
    
    best = {'sharpe': -99}
    
    for thresh in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]:
        trade_up = p_test > thresh
        trade_down = p_test < (1 - thresh)
        mask = trade_up | trade_down
        if mask.sum() < 10:
            continue
        
        p_dir = trade_up[mask].astype(int)
        y_dir = y_test[mask]
        r_dir = np.abs(r_test[mask])
        
        strat_ret = np.where(p_dir == y_dir, r_dir, -r_dir)
        net_ret = strat_ret - 0.02 * r_dir  # taker costs for daily markets
        sharpe = np.mean(net_ret) / np.std(net_ret) * np.sqrt(252) if np.std(net_ret) > 0 else 0
        acc = accuracy_score(y_dir, p_dir)
        
        if sharpe > best['sharpe']:
            best = {'sharpe': sharpe, 'thresh': thresh, 'acc': acc,
                    'trade_pct': mask.mean(), 'ev': np.mean(net_ret)}
    
    return best


def main():
    print("="*70)
    print("MODEL B: DAILY DIRECTION")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    df, feat_cols = load_data()
    lgb_preds, lr_preds, fold_results, fi = train_model_b(df, feat_cols)
    
    # Results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    mean_lgb_acc = np.mean([r['lgb_acc'] for r in fold_results])
    mean_lr_acc  = np.mean([r['lr_acc']  for r in fold_results])
    mean_lgb_auc = np.mean([r['lgb_auc'] for r in fold_results])
    mean_lr_auc  = np.mean([r['lr_auc']  for r in fold_results])
    
    print(f"  LightGBM — Mean acc: {mean_lgb_acc:.4f}, Mean AUC: {mean_lgb_auc:.4f}")
    print(f"  LogReg   — Mean acc: {mean_lr_acc:.4f}, Mean AUC: {mean_lr_auc:.4f}")
    
    # Sharpe analysis
    lgb_sharpe = sharpe_analysis(df, lgb_preds, 'LightGBM')
    lr_sharpe  = sharpe_analysis(df, lr_preds,  'LogReg')
    
    print(f"\n  LightGBM Sharpe: {lgb_sharpe['sharpe']:.2f} (thresh={lgb_sharpe.get('thresh',0.5):.2f}, "
          f"trade={lgb_sharpe.get('trade_pct',0):.0%}, acc={lgb_sharpe.get('acc',0):.4f})")
    print(f"  LogReg   Sharpe: {lr_sharpe['sharpe']:.2f} (thresh={lr_sharpe.get('thresh',0.5):.2f}, "
          f"trade={lr_sharpe.get('trade_pct',0):.0%}, acc={lr_sharpe.get('acc',0):.4f})")
    
    # Top features
    print(f"\n  Top 10 features (LightGBM):")
    for _, row in fi.head(10).iterrows():
        print(f"    {row['feature']:30s}  {row['importance']:4.0f}")
    
    # Gate check
    gate_acc = max(mean_lgb_acc, mean_lr_acc) > 0.54
    gate_auc = max(mean_lgb_auc, mean_lr_auc) > 0.56
    
    print(f"\n  {'='*50}")
    print(f"  GATE CHECK — Model B (Daily Direction)")
    print(f"  Accuracy > 54%: {max(mean_lgb_acc, mean_lr_acc):.1%} {'✅' if gate_acc else '❌'}")
    print(f"  AUC > 0.56:     {max(mean_lgb_auc, mean_lr_auc):.4f} {'✅' if gate_auc else '❌'}")
    print(f"  Result: {'PASS ✅' if gate_acc and gate_auc else 'FAIL ❌'}")
    print(f"  {'='*50}")
    
    # Save
    results = {
        'model': 'B_daily_direction',
        'timestamp': datetime.now().isoformat(),
        'n_trading_days': len(df),
        'mean_lgb_acc': mean_lgb_acc, 'mean_lr_acc': mean_lr_acc,
        'mean_lgb_auc': mean_lgb_auc, 'mean_lr_auc': mean_lr_auc,
        'lgb_sharpe': lgb_sharpe, 'lr_sharpe': lr_sharpe,
        'fold_results': fold_results,
        'top_features': fi.head(15).to_dict('records'),
    }
    with open(MODEL_DIR / "model_b_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: data/models/model_b_results.json")
    
    return results


if __name__ == '__main__':
    results = main()
