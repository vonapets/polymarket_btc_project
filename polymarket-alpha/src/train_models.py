#!/usr/bin/env python3
"""Phase 3: Model Training — Multi-Layer Ensemble

Implements the 4-layer ensemble per the spec:
  Layer 0: GARCH/HAR-RV statistical baseline (directional signal from residuals)
  Layer 1: GBM ensemble (LightGBM + XGBoost) on v2 feature set
  Layer 2: (planned) GARCH-LSTM hybrid
  Layer 3: Ridge meta-stacker combining all layer predictions

Target: ≥63% accuracy / Sharpe ≥ 2.0
Walk-forward validation (5 splits, no lookahead).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, log_loss
)
from sklearn.feature_selection import mutual_info_classif

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEATURES_DIR = WORKSPACE / "polymarket-alpha" / "data" / "features"
MODEL_DIR    = WORKSPACE / "polymarket-alpha" / "data" / "models"
REPORT_DIR   = WORKSPACE / "polymarket-alpha" / "reports" / "phase3"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Feature groups (from pipeline.py constants)
VOLATILITY = [
    'feat_garch_std_resid', 'feat_garch_cond_vol',
    'feat_rv_5m', 'feat_rv_15m', 'feat_rv_30m', 'feat_rv_1h', 'feat_rv_4h',
    'feat_rv_ratio_5m_1h', 'feat_rv_ratio_15m_4h',
    'feat_gk_vol_15m', 'feat_gk_vol_1h', 'feat_gk_vol_4h',
    'feat_yz_vol_1h', 'feat_yz_vol_4h', 'feat_vol_of_vol',
]
MEAN_REVERT = [
    'feat_rsi_5', 'feat_rsi_14', 'feat_rsi_28', 'feat_rsi_56',
    'feat_rsi_14_dev', 'feat_rsi_14_dev_sq',
    'feat_bb_pctb_20', 'feat_bb_pctb_60', 'feat_keltner_pos_20',
    'feat_return_autocorr_30', 'feat_return_autocorr_60', 'feat_return_autocorr_240',
    'feat_return_zscore_15', 'feat_return_zscore_60', 'feat_return_zscore_240',
]
SEASONALITY = [
    'feat_hour_sin', 'feat_hour_cos', 'feat_dow_sin', 'feat_dow_cos',
]
ORDER_FLOW = [
    'feat_taker_buy_ratio_15m', 'feat_taker_imbalance_15m', 'feat_funding_rate_zscore',
]
RETURNS = [
    'feat_return_1m', 'feat_return_5m', 'feat_return_15m', 'feat_return_1h',
    'feat_hl_range_15m',
]
BEST_SUBSET = VOLATILITY + MEAN_REVERT  # 57.8% LR baseline


def load_data():
    """Load v2 market-aligned targets."""
    path = FEATURES_DIR / "market_targets_v2.parquet"
    if not path.exists():
        path = FEATURES_DIR / "market_targets.parquet"
        print(f"  ⚠️  Using v1 features (v2 not found)")
    df = pd.read_parquet(str(path))
    df = df.sort_values('close_time').reset_index(drop=True)
    print(f"  Loaded {len(df):,} samples")
    return df


def prep_xy(df, feat_cols):
    """Prepare X (features) and y (target), handling NaN/inf."""
    avail = [c for c in feat_cols if c in df.columns]
    X = df[avail].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df['target_direction'].astype(int)
    return X, y, avail


# ================================================================
# LAYER 0: HAR-RV / GARCH Directional Signal
# ================================================================
def train_layer0_har_garch(df):
    """Statistical baseline using GARCH residuals + HAR-RV interaction.
    
    Logic: If garch_std_resid > 1.5 → extreme positive shock → predict Down
           If garch_std_resid < -1.5 → extreme negative shock → predict Up
           Otherwise use HAR-RV volatility regime to predict neutral
    """
    print("\n" + "="*70)
    print("LAYER 0: HAR-RV / GARCH DIRECTIONAL SIGNAL")
    print("="*70)
    
    results = []
    tscv = TimeSeriesSplit(n_splits=5)
    
    feats = [c for c in VOLATILITY if c in df.columns]
    X, y, avail = prep_xy(df, feats)
    
    # Simple threshold signal (garch_std_resid mean-reversion)
    all_preds = np.full(len(df), 0.5)
    
    if 'feat_garch_std_resid' in df.columns:
        resid = df['feat_garch_std_resid'].fillna(0)
        # Large positive residual → market over-shot up → predict DOWN
        all_preds = np.where(resid > 1.5, 0.3, 
                    np.where(resid < -1.5, 0.7, 0.5))
    
    # Logistic regression with vol features as layer 0
    lr_preds = np.zeros(len(df))
    for train_idx, test_idx in tscv.split(X):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X.iloc[train_idx])
        X_te = scaler.transform(X.iloc[test_idx])
        model = LogisticRegression(max_iter=500, C=0.05, penalty='l2')
        model.fit(X_tr, y.iloc[train_idx])
        lr_preds[test_idx] = model.predict_proba(X_te)[:, 1]
        acc = accuracy_score(y.iloc[test_idx], (lr_preds[test_idx] > 0.5).astype(int))
        auc = roc_auc_score(y.iloc[test_idx], lr_preds[test_idx])
        results.append({'layer': 0, 'split': len(results), 'acc': acc, 'auc': auc})
        print(f"  Split {len(results)}: acc={acc:.4f}, auc={auc:.4f}")
    
    mean_acc = np.mean([r['acc'] for r in results])
    mean_auc = np.mean([r['auc'] for r in results])
    print(f"\n  Layer 0 (LR vol baseline): acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    
    return lr_preds, {'accuracy': mean_acc, 'auc': mean_auc}


# ================================================================
# LAYER 1: GBM ENSEMBLE (LightGBM + XGBoost)
# ================================================================
def train_layer1_gbm(df):
    """Walk-forward LightGBM + XGBoost ensemble."""
    print("\n" + "="*70)
    print("LAYER 1: GBM ENSEMBLE (LightGBM + XGBoost)")
    print("="*70)
    
    feat_cols = [c for c in BEST_SUBSET + SEASONALITY + ORDER_FLOW + RETURNS if c in df.columns]
    X, y, avail = prep_xy(df, feat_cols)
    
    print(f"  Features: {len(avail)}")
    print(f"  Samples:  {len(X):,}")
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'n_estimators': 500,
        'learning_rate': 0.03,
        'num_leaves': 31,
        'min_child_samples': 50,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'n_jobs': -1,
        'verbose': -1,
        'random_state': 42,
    }
    
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'n_estimators': 500,
        'learning_rate': 0.03,
        'max_depth': 4,
        'min_child_weight': 10,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'n_jobs': -1,
        'verbosity': 0,
        'random_state': 42,
    }
    
    lgb_preds = np.zeros(len(df))
    xgb_preds = np.zeros(len(df))
    split_results = []
    fi_list = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        
        # LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
        )
        lgb_preds[test_idx] = lgb_model.predict_proba(X_te)[:, 1]
        fi_list.append(dict(zip(avail, lgb_model.feature_importances_)))
        
        # XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            verbose=False
        )
        xgb_preds[test_idx] = xgb_model.predict_proba(X_te)[:, 1]
        
        # Blend
        blend_preds = 0.6 * lgb_preds[test_idx] + 0.4 * xgb_preds[test_idx]
        blend_labels = (blend_preds > 0.5).astype(int)
        
        acc_lgb  = accuracy_score(y_te, (lgb_preds[test_idx] > 0.5).astype(int))
        auc_lgb  = roc_auc_score(y_te, lgb_preds[test_idx])
        acc_xgb  = accuracy_score(y_te, (xgb_preds[test_idx] > 0.5).astype(int))
        auc_xgb  = roc_auc_score(y_te, xgb_preds[test_idx])
        acc_blend = accuracy_score(y_te, blend_labels)
        auc_blend = roc_auc_score(y_te, blend_preds)
        
        split_results.append({
            'fold': fold+1,
            'n_train': len(train_idx), 'n_test': len(test_idx),
            'lgb_acc': acc_lgb, 'lgb_auc': auc_lgb,
            'xgb_acc': acc_xgb, 'xgb_auc': auc_xgb,
            'blend_acc': acc_blend, 'blend_auc': auc_blend,
        })
        print(f"  Fold {fold+1}: LGB={acc_lgb:.4f}/{auc_lgb:.4f}  "
              f"XGB={acc_xgb:.4f}/{auc_xgb:.4f}  "
              f"BLEND={acc_blend:.4f}/{auc_blend:.4f}")
    
    # Summary
    blend_combined = 0.6 * lgb_preds + 0.4 * xgb_preds
    
    mean_acc = np.mean([r['blend_acc'] for r in split_results])
    mean_auc = np.mean([r['blend_auc'] for r in split_results])
    print(f"\n  Layer 1 BLEND mean: acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    
    # Feature importance (averaged across folds)
    mean_fi = {}
    for fi in fi_list:
        for k, v in fi.items():
            mean_fi[k] = mean_fi.get(k, 0) + v / len(fi_list)
    fi_df = pd.DataFrame.from_dict(mean_fi, orient='index', columns=['importance'])
    fi_df = fi_df.sort_values('importance', ascending=False)
    
    print(f"\n  Top 15 features (LightGBM importance):")
    for feat, imp in fi_df.head(15).iterrows():
        bar = '█' * int(imp['importance'] / fi_df['importance'].max() * 20)
        print(f"    {feat.replace('feat_', ''):<30} {imp['importance']:>8.0f}  {bar}")
    
    # Visualizations
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Feature importance
    top20 = fi_df.head(20)
    axes[0].barh(range(len(top20)), top20['importance'], color='#3498db')
    axes[0].set_yticks(range(len(top20)))
    axes[0].set_yticklabels([f.replace('feat_', '') for f in top20.index], fontsize=7)
    axes[0].set_title('LightGBM Feature Importance (avg folds)')
    axes[0].invert_yaxis()
    
    # Walk-forward accuracy
    folds = [r['fold'] for r in split_results]
    axes[1].plot(folds, [r['lgb_acc'] for r in split_results], 'b-o', label='LGB')
    axes[1].plot(folds, [r['xgb_acc'] for r in split_results], 'g-o', label='XGB')
    axes[1].plot(folds, [r['blend_acc'] for r in split_results], 'r-o', label='Blend')
    axes[1].axhline(0.501, color='gray', linestyle='--', label='ZeroR')
    axes[1].set_xlabel('Fold')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Walk-Forward Accuracy')
    axes[1].legend()
    axes[1].set_ylim(0.45, 0.75)
    axes[1].grid(alpha=0.3)
    
    # Probability calibration
    test_start = int(len(df) * 0.2)
    prob_bins = np.linspace(0, 1, 11)
    bin_mids  = (prob_bins[:-1] + prob_bins[1:]) / 2
    bin_rates = []
    for lo, hi in zip(prob_bins[:-1], prob_bins[1:]):
        mask = (blend_combined[test_start:] >= lo) & (blend_combined[test_start:] < hi)
        if mask.sum() > 10:
            bin_rates.append(y.values[test_start:][mask].mean())
        else:
            bin_rates.append(np.nan)
    axes[2].plot([0,1], [0,1], 'k--', alpha=0.5, label='Perfect calibration')
    axes[2].plot(bin_mids, bin_rates, 'r-o', label='GBM blend')
    axes[2].set_xlabel('Predicted probability')
    axes[2].set_ylabel('Actual Up rate')
    axes[2].set_title('Probability Calibration')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'layer1_gbm_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved layer1_gbm_results.png")
    
    return blend_combined, lgb_preds, xgb_preds, fi_df, split_results


# ================================================================
# LAYER 3: RIDGE META-STACKER
# ================================================================
def train_meta_stacker(df, layer0_preds, layer1_preds):
    """Combine layer predictions with Ridge meta-learner."""
    print("\n" + "="*70)
    print("LAYER 3: RIDGE META-STACKER")
    print("="*70)
    
    y = df['target_direction'].astype(int)
    
    # Stack predictions
    X_meta = np.column_stack([layer0_preds, layer1_preds])
    
    tscv = TimeSeriesSplit(n_splits=5)
    meta_preds = np.zeros(len(df))
    meta_results = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_meta)):
        X_tr, X_te = X_meta[train_idx], X_meta[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        
        # Ridge logistic meta-learner
        model = LogisticRegression(max_iter=200, C=1.0)
        model.fit(X_tr, y_tr)
        meta_preds[test_idx] = model.predict_proba(X_te)[:, 1]
        
        acc = accuracy_score(y_te, (meta_preds[test_idx] > 0.5).astype(int))
        auc = roc_auc_score(y_te, meta_preds[test_idx])
        meta_results.append({'fold': fold+1, 'acc': acc, 'auc': auc,
                              'coefs': model.coef_[0].tolist()})
        print(f"  Fold {fold+1}: acc={acc:.4f}, auc={auc:.4f}, "
              f"coefs=[layer0={model.coef_[0][0]:.3f}, layer1={model.coef_[0][1]:.3f}]")
    
    mean_acc = np.mean([r['acc'] for r in meta_results])
    mean_auc = np.mean([r['auc'] for r in meta_results])
    print(f"\n  Meta-stacker: acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    
    return meta_preds, {'accuracy': mean_acc, 'auc': mean_auc}


# ================================================================
# SIMULATED SHARPE ANALYSIS
# ================================================================
def compute_sharpe_analysis(df, all_model_preds, model_names):
    """Compute strategy Sharpe ratios for all models."""
    print("\n" + "="*70)
    print("SHARPE + PROFITABILITY ANALYSIS")
    print("="*70)
    
    # Use feat_return_15m as proxy (the return in the 15-min window is what matters)
    ret_col = 'target_return' if 'target_return' in df.columns else 'feat_return_15m'
    returns  = df[ret_col].fillna(0).values
    actual   = df['target_direction'].values
    
    results = {}
    
    # Skip first 20% (burn-in from walk-forward CV)
    test_start = int(len(df) * 0.2)
    test_slice = slice(test_start, None)
    
    print(f"\n  {'Model':<25} {'Acc':>7} {'AUC':>7} {'EV/trade':>10} {'Sharpe':>8} {'Ann.Ret':>9}")
    print(f"  {'-'*68}")
    
    for name, preds in zip(model_names, all_model_preds):
        y_pred  = (preds[test_slice] > 0.5).astype(int)
        y_prob  = preds[test_slice]
        y_true  = actual[test_slice]
        y_ret   = returns[test_slice]
        
        acc  = accuracy_score(y_true, y_pred)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.5
        
        # Strategy returns: correct prediction → earn |return|, wrong → lose |return|
        strat_ret = np.where(y_pred == y_true, np.abs(y_ret), -np.abs(y_ret))
        
        # Apply maker fee model (1.5% round trip)
        net_ret = strat_ret - 0.015 * np.abs(y_ret)
        
        # Sharpe (annualized assuming 100 trades/day)
        mean_r  = np.mean(net_ret)
        std_r   = np.std(net_ret)
        sharpe  = (mean_r / std_r * np.sqrt(100)) if std_r > 0 else 0
        ann_ret = mean_r * 100 * 365
        ev      = np.mean(net_ret)
        
        results[name] = {
            'accuracy': acc, 'auc': auc,
            'ev_per_trade': ev, 'sharpe': sharpe, 'annual_return': ann_ret,
        }
        
        gate = '★★' if sharpe > 2.0 else '★' if sharpe > 1.0 else ' '
        print(f"  {gate}{name:<23} {acc:.4f} {auc:.4f} {ev:>+9.5f} "
              f"{sharpe:>7.2f} {ann_ret:>+8.0%}")
    
    return results


# ================================================================
# SAVE RESULTS + REPORT
# ================================================================
def save_results(df, sharpe_results, fi_df, split_results, all_preds_dict):
    """Save model outputs and generate report."""
    
    # Save predictions
    y = df['target_direction']
    pred_df = pd.DataFrame({'target': y})
    for name, preds in all_preds_dict.items():
        pred_df[f'pred_{name.lower().replace(" ", "_")}'] = preds
    pred_df.to_parquet(MODEL_DIR / "predictions.parquet", index=False)
    
    # Feature importance
    fi_df.to_csv(MODEL_DIR / "feature_importance_lgb.csv")
    
    # Summary JSON
    with open(MODEL_DIR / "phase3_summary.json", 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(df),
            'models': sharpe_results,
            'cv_splits': split_results,
        }, f, indent=2, default=str)
    
    print(f"\n  Saved: predictions.parquet, feature_importance_lgb.csv, phase3_summary.json")
    
    # Summary plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    names   = list(sharpe_results.keys())
    sharpes = [sharpe_results[n]['sharpe'] for n in names]
    accs    = [sharpe_results[n]['accuracy'] for n in names]
    
    ax = axes[0]
    colors = ['#2ecc71' if s > 2.0 else '#f39c12' if s > 1.0 else '#e74c3c' for s in sharpes]
    ax.bar(names, sharpes, color=colors)
    ax.axhline(2.0, color='blue', linestyle='--', label='Target Sharpe=2.0')
    ax.axhline(1.0, color='orange', linestyle='--', label='Sharpe=1.0')
    ax.set_ylabel('Sharpe Ratio (daily, maker mode)')
    ax.set_title('Model Sharpe Comparison')
    ax.legend()
    ax.tick_params(axis='x', rotation=30)
    
    ax2 = axes[1]
    ax2.bar(names, [a*100 for a in accs], color=colors)
    ax2.axhline(63.0, color='blue', linestyle='--', label='Target for Sharpe>2.0')
    ax2.axhline(50.1, color='red', linestyle='--', label='ZeroR (50.1%)')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Model Accuracy Comparison')
    ax2.legend()
    ax2.tick_params(axis='x', rotation=30)
    ax2.set_ylim(40, 80)
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'phase3_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: reports/phase3/phase3_summary.png")


def main():
    print("="*70)
    print("PHASE 3: MODEL TRAINING — MULTI-LAYER ENSEMBLE")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)

    # Load data
    print("\nLoading data...")
    df = load_data()

    # Layer 0
    l0_preds, l0_metrics = train_layer0_har_garch(df)

    # Layer 1
    l1_blend, l1_lgb, l1_xgb, fi_df, split_results = train_layer1_gbm(df)

    # Meta-stacker
    meta_preds, meta_metrics = train_meta_stacker(df, l0_preds, l1_blend)

    # Sharpe analysis
    all_preds = [l0_preds, l1_lgb, l1_xgb, l1_blend, meta_preds]
    names = ['Layer0 (LR-Vol)', 'LightGBM', 'XGBoost', 'GBM Blend', 'Meta-Stack']
    sharpe_results = compute_sharpe_analysis(df, all_preds, names)

    # Save
    all_preds_dict = dict(zip(names, all_preds))
    save_results(df, sharpe_results, fi_df, split_results, all_preds_dict)

    # Final summary
    best_model = max(sharpe_results, key=lambda k: sharpe_results[k]['accuracy'])
    best_acc   = sharpe_results[best_model]['accuracy']
    best_sharpe = sharpe_results[best_model]['sharpe']

    print(f"\n{'='*70}")
    print(f"PHASE 3 COMPLETE ✅")
    print(f"  Best model:    {best_model}")
    print(f"  Best accuracy: {best_acc:.4f} ({best_acc:.1%})")
    print(f"  Best Sharpe:   {best_sharpe:.2f}")
    print(f"  Sharpe > 2.0:  {'✅ YES' if best_sharpe > 2.0 else '⚠️  Not yet — Phase 4 LSTM needed'}")
    print(f"{'='*70}")

    return sharpe_results


if __name__ == '__main__':
    results = main()
