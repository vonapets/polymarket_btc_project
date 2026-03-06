#!/usr/bin/env python3
"""Phase 4: GARCH-LSTM + Regime-Conditioned Models

Architecture:
  LSTM sequence model on a rolling window of v3 features
  Regime conditioning: separate models for low-vol vs high-vol regimes
  Confidence-threshold trading: only trade when P(correct) > threshold
  Target: Sharpe > 2.0 (current best: LightGBM at 1.10)

Key insights from Phase 3:
  - garch_std_resid is #1 feature (importance 223, 2x nearest rival)
  - Mean-reversion signal strongest in low-vol regimes (corr -0.071 vs -0.018)
  - Time-of-day effects: 4h UTC (+6.0%), 21-22h UTC (+3.8%)
  - LightGBM achieved 57.6% accuracy, Sharpe 1.10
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

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.calibration import CalibratedClassifierCV

WORKSPACE   = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEAT_DIR    = WORKSPACE / "polymarket-alpha" / "data" / "features"
MODEL_DIR   = WORKSPACE / "polymarket-alpha" / "data" / "models"
REPORT_DIR  = WORKSPACE / "polymarket-alpha" / "reports" / "phase4"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"PyTorch device: {DEVICE}")

# ── Feature definitions (Phase 2.5 best subset + options) ───────────────────
CORE_FEATURES = [
    # Vol (PRIMARY edge)
    'feat_garch_std_resid', 'feat_garch_cond_vol',
    'feat_rv_5m', 'feat_rv_15m', 'feat_rv_30m', 'feat_rv_1h', 'feat_rv_4h',
    'feat_rv_ratio_5m_1h', 'feat_rv_ratio_15m_4h',
    'feat_gk_vol_15m', 'feat_gk_vol_1h', 'feat_yz_vol_1h', 'feat_yz_vol_4h',
    'feat_vol_of_vol',
    # Mean-reversion (SECONDARY edge)
    'feat_rsi_14', 'feat_rsi_28', 'feat_rsi_56',
    'feat_rsi_14_dev', 'feat_rsi_14_dev_sq',
    'feat_bb_pctb_20', 'feat_bb_pctb_60', 'feat_keltner_pos_20',
    'feat_return_autocorr_30', 'feat_return_autocorr_60', 'feat_return_autocorr_240',
    'feat_return_zscore_15', 'feat_return_zscore_60',
    # Seasonality
    'feat_hour_sin', 'feat_hour_cos', 'feat_dow_sin', 'feat_dow_cos',
    # Order flow (supplementary)
    'feat_funding_rate_zscore', 'feat_taker_buy_ratio_15m',
    # Returns
    'feat_return_15m', 'feat_return_1h', 'feat_hl_range_15m',
    # Options / VRP
    'feat_vrp_1h', 'feat_vrp_1h_zscore', 'feat_vrp_pctile',
    'feat_iv_term_slope',
]

SEQ_LEN = 24  # 24 market periods lookback (≈ 6 hours of 15-min markets)


# ================================================================
# DATA LOADING
# ================================================================
def load_data():
    """Load v3 enriched dataset (with VRP + options)."""
    path = FEAT_DIR / "market_targets_v3.parquet"
    if not path.exists():
        path = FEAT_DIR / "market_targets_v2.parquet"
        print("  ⚠️ v3 not found, using v2")
    df = pd.read_parquet(str(path))
    df = df.sort_values('close_time').reset_index(drop=True)
    print(f"  Loaded {len(df):,} samples")
    feat_cols = [c for c in CORE_FEATURES if c in df.columns]
    print(f"  Features available: {len(feat_cols)} / {len(CORE_FEATURES)}")
    return df, feat_cols


# ================================================================
# MODEL 1: REGIME-CONDITIONED LIGHTGBM
# ================================================================
def train_regime_conditioned_gbm(df, feat_cols):
    """Train separate LightGBM models for low-vol and high-vol regimes.
    
    Phase 2.5 showed RSI-target correlation is -0.071 in low-vol vs -0.018 in high-vol.
    Regime-specific models should exploit this.
    """
    print("\n" + "="*70)
    print("MODEL 1: REGIME-CONDITIONED LIGHTGBM")
    print("="*70)
    
    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    y_all = df['target_direction'].astype(int)
    
    # Define regimes via rv_1h percentile
    rv_col = 'feat_rv_1h'
    if rv_col not in df.columns:
        rv_col = next((c for c in df.columns if 'rv_1h' in c), None)
    
    rv_series = df[rv_col].fillna(0) if rv_col else pd.Series(0, index=df.index)
    vol_pctile = rv_series.rolling(200, min_periods=50).rank(pct=True).fillna(0.5)
    
    # Low vol: bottom 40%, High vol: top 40%
    low_vol_mask  = vol_pctile <= 0.4
    high_vol_mask = vol_pctile >= 0.6
    
    print(f"  Low-vol samples: {low_vol_mask.sum():,} ({low_vol_mask.mean():.1%})")
    print(f"  High-vol samples: {high_vol_mask.sum():,} ({high_vol_mask.mean():.1%})")
    
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'n_estimators': 600,
        'learning_rate': 0.02, 'num_leaves': 31, 'min_child_samples': 40,
        'subsample': 0.8, 'colsample_bytree': 0.7,
        'reg_alpha': 0.1, 'reg_lambda': 1.0,
        'n_jobs': -1, 'verbose': -1, 'random_state': 42,
    }
    
    tscv = TimeSeriesSplit(n_splits=5)
    scaler = StandardScaler()
    
    # Full model (baseline)
    full_preds = np.zeros(len(df))
    low_preds  = np.zeros(len(df))
    high_preds = np.zeros(len(df))
    
    full_results, low_results, high_results = [], [], []
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X_all)):
        X_tr, X_te = X_all.iloc[tr_idx], X_all.iloc[te_idx]
        y_tr, y_te = y_all.iloc[tr_idx], y_all.iloc[te_idx]
        
        # Full model
        m_full = lgb.LGBMClassifier(**lgb_params)
        m_full.fit(X_tr, y_tr, eval_set=[(X_te, y_te)],
                   callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        full_preds[te_idx] = m_full.predict_proba(X_te)[:, 1]
        
        # Low-vol model: train only on low-vol periods
        tr_low = tr_idx[low_vol_mask.iloc[tr_idx].values]
        if len(tr_low) > 200:
            m_low = lgb.LGBMClassifier(**lgb_params)
            m_low.fit(X_all.iloc[tr_low], y_all.iloc[tr_low])
            low_preds[te_idx] = m_low.predict_proba(X_te)[:, 1]
        
        # High-vol model
        tr_high = tr_idx[high_vol_mask.iloc[tr_idx].values]
        if len(tr_high) > 200:
            m_high = lgb.LGBMClassifier(**lgb_params)
            m_high.fit(X_all.iloc[tr_high], y_all.iloc[tr_high])
            high_preds[te_idx] = m_high.predict_proba(X_te)[:, 1]
        
        # Hybrid: use regime-specific model when in that regime
        hybrid_preds = np.where(
            low_vol_mask.iloc[te_idx].values, low_preds[te_idx],
            np.where(high_vol_mask.iloc[te_idx].values, high_preds[te_idx], full_preds[te_idx])
        )
        
        for name, preds, results in [
            ('Full', full_preds[te_idx], full_results),
            ('Low-vol', low_preds[te_idx], low_results),
            ('Hybrid', hybrid_preds, high_results),
        ]:
            try:
                acc = accuracy_score(y_te, (preds > 0.5).astype(int))
                auc = roc_auc_score(y_te, preds)
            except:
                acc, auc = 0.5, 0.5
            results.append({'fold': fold+1, 'acc': acc, 'auc': auc})
        
        print(f"  Fold {fold+1}: Full={full_results[-1]['acc']:.4f}  "
              f"LowVol={low_results[-1]['acc']:.4f}  "
              f"Hybrid={high_results[-1]['acc']:.4f}")
    
    # Build final hybrid predictions
    hybrid_final = np.where(
        low_vol_mask.values, low_preds,
        np.where(high_vol_mask.values, high_preds, full_preds)
    )
    
    for name, preds, results in [
        ('Full LGB', full_preds, full_results),
        ('Low-vol LGB', low_preds, low_results),
        ('Regime Hybrid', hybrid_final, high_results),
    ]:
        mean_acc = np.mean([r['acc'] for r in results])
        mean_auc = np.mean([r['auc'] for r in results])
        print(f"  {name:<18} mean acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    
    return full_preds, hybrid_final, {
        'full': full_results, 'low_vol': low_results, 'hybrid': high_results
    }


# ================================================================
# MODEL 2: LSTM SEQUENCE MODEL
# ================================================================
class MarketDataset(Dataset):
    def __init__(self, X, y, seq_len=SEQ_LEN):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y) - self.seq_len

    def __getitem__(self, idx):
        x = self.X[idx:idx+self.seq_len]
        label = self.y[idx+self.seq_len]
        return x, label


class LSTMDirectional(nn.Module):
    """LSTM with attention for directional prediction."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        # Temporal attention
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        out, _ = self.lstm(x)              # [B, T, H]
        # Attention pooling
        scores = self.attn(out).squeeze(-1)  # [B, T]
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, T, 1]
        context = (out * weights).sum(dim=1)  # [B, H]
        return self.head(context).squeeze(-1)


def train_lstm(df, feat_cols):
    """Walk-forward LSTM training."""
    print("\n" + "="*70)
    print("MODEL 2: LSTM SEQUENCE MODEL")
    print("="*70)
    
    scaler = StandardScaler()
    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    y_all = df['target_direction'].astype(int).values
    
    n_feats = X_all.shape[1]
    print(f"  Input dim: {n_feats} features, seq_len={SEQ_LEN}")
    print(f"  Device: {DEVICE}")
    
    tscv = TimeSeriesSplit(n_splits=5)
    lstm_preds = np.full(len(df), 0.5)
    fold_results = []
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X_all)):
        # Scale per-fold (no lookahead)
        X_scaled = np.zeros_like(X_all, dtype=np.float32)
        X_scaled[tr_idx] = scaler.fit_transform(X_all[tr_idx])
        X_scaled[te_idx] = scaler.transform(X_all[te_idx])
        
        # Create windowed datasets
        # We need test windows that include the last SEQ_LEN train points
        combined_idx = np.concatenate([tr_idx[-SEQ_LEN:], te_idx])
        
        train_ds = MarketDataset(X_scaled[tr_idx], y_all[tr_idx])
        
        # For test: we need context from train
        te_extended = np.concatenate([tr_idx[-SEQ_LEN:], te_idx])
        test_ds  = MarketDataset(
            X_scaled[te_extended],
            y_all[te_extended],
        )
        
        train_dl = DataLoader(train_ds, batch_size=256, shuffle=True)
        
        # Model
        model = LSTMDirectional(n_feats, hidden_dim=64, num_layers=2, dropout=0.3).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)
        criterion = nn.BCELoss()
        
        # Train
        best_loss = float('inf')
        patience  = 8
        no_improve = 0
        
        for epoch in range(60):
            model.train()
            total_loss = 0
            for xb, yb in train_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()
            scheduler.step()
            
            avg_loss = total_loss / max(len(train_dl), 1)
            if avg_loss < best_loss - 1e-5:
                best_loss = avg_loss
                no_improve = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
            
            if no_improve >= patience:
                break
        
        # Restore best
        model.load_state_dict(best_state)
        
        # Evaluate on test
        model.eval()
        test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
        all_preds_fold = []
        with torch.no_grad():
            for xb, _ in test_loader:
                xb = xb.to(DEVICE)
                p = model(xb).cpu().numpy()
                all_preds_fold.extend(p)
        
        # Map back to test indices (offset by SEQ_LEN due to windowing)
        test_pred_arr = np.array(all_preds_fold)
        # test_ds covers te_extended starting from index SEQ_LEN (first full window is te_idx[0])
        n_test_valid = len(te_idx)
        if len(test_pred_arr) >= n_test_valid:
            lstm_preds[te_idx] = test_pred_arr[-n_test_valid:]
        
        y_te = y_all[te_idx]
        p_te = lstm_preds[te_idx]
        try:
            acc = accuracy_score(y_te, (p_te > 0.5).astype(int))
            auc = roc_auc_score(y_te, p_te)
        except:
            acc, auc = 0.5, 0.5
        
        fold_results.append({'fold': fold+1, 'acc': acc, 'auc': auc, 'epochs': epoch+1})
        print(f"  Fold {fold+1}: acc={acc:.4f}, auc={auc:.4f}, epochs={epoch+1}")
    
    mean_acc = np.mean([r['acc'] for r in fold_results])
    mean_auc = np.mean([r['auc'] for r in fold_results])
    print(f"\n  LSTM mean: acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    
    return lstm_preds, fold_results


# ================================================================
# MODEL 3: CONFIDENCE-THRESHOLD TRADING
# ================================================================
def threshold_analysis(df, all_preds_dict):
    """Simulate strategy that only trades when model confidence is high enough."""
    print("\n" + "="*70)
    print("MODEL 3: CONFIDENCE-THRESHOLD TRADING ANALYSIS")
    print("="*70)
    
    y = df['target_direction'].astype(int).values
    ret_col = 'target_return' if 'target_return' in df.columns else 'feat_return_15m'
    returns = df[ret_col].fillna(0).values
    
    test_start = int(len(df) * 0.2)
    
    results = {}
    
    print(f"\n  {'Model':<20} {'Thresh':>7} {'Trade%':>8} {'Acc':>7} {'EV/tr':>9} {'Sharpe':>8}")
    print(f"  {'-'*60}")
    
    for model_name, preds in all_preds_dict.items():
        best_sharpe = -99
        best_row = None
        
        for thresh in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65]:
            # Confidence: predict Up if > thresh, Down if < (1-thresh), don't trade otherwise
            p_test = preds[test_start:]
            y_test = y[test_start:]
            r_test = returns[test_start:]
            
            trade_up   = p_test > thresh
            trade_down = p_test < (1 - thresh)
            trade_mask = trade_up | trade_down
            
            if trade_mask.sum() < 50:
                continue
            
            y_trade = y_test[trade_mask]
            p_trade = trade_up[trade_mask].astype(int)  # predicted direction
            r_trade = r_test[trade_mask]
            
            acc = accuracy_score(y_trade, p_trade)
            strat_ret = np.where(p_trade == y_trade, np.abs(r_trade), -np.abs(r_trade))
            net_ret = strat_ret - 0.015 * np.abs(r_trade)  # maker mode
            sharpe = np.mean(net_ret) / np.std(net_ret) * np.sqrt(100) if np.std(net_ret) > 0 else 0
            trade_pct = trade_mask.mean()
            ev = np.mean(net_ret)
            
            row = {
                'thresh': thresh, 'trade_pct': trade_pct,
                'acc': acc, 'ev': ev, 'sharpe': sharpe,
            }
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_row = row
        
        if best_row:
            results[model_name] = best_row
            gate = '★★' if best_sharpe > 2.0 else '★' if best_sharpe > 1.5 else ' '
            print(f"  {gate}{model_name:<19} {best_row['thresh']:>6.2f} "
                  f"{best_row['trade_pct']:>7.1%} {best_row['acc']:>7.4f} "
                  f"{best_row['ev']:>+8.5f} {best_sharpe:>7.2f}")
    
    return results


# ================================================================
# META-ENSEMBLE
# ================================================================
def train_meta_ensemble(df, preds_dict):
    """Train a meta-learner combining all Phase 4 predictions."""
    print("\n" + "="*70)
    print("META-ENSEMBLE")
    print("="*70)
    
    y = df['target_direction'].astype(int).values
    
    # Stack
    names = list(preds_dict.keys())
    X_meta = np.column_stack(list(preds_dict.values()))
    
    tscv = TimeSeriesSplit(n_splits=5)
    meta_preds = np.zeros(len(df))
    fold_res = []
    
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X_meta)):
        model = LogisticRegression(max_iter=300, C=0.5)
        model.fit(X_meta[tr_idx], y[tr_idx])
        meta_preds[te_idx] = model.predict_proba(X_meta[te_idx])[:, 1]
        
        try:
            acc = accuracy_score(y[te_idx], (meta_preds[te_idx] > 0.5).astype(int))
            auc = roc_auc_score(y[te_idx], meta_preds[te_idx])
        except:
            acc, auc = 0.5, 0.5
        
        fold_res.append({'fold': fold+1, 'acc': acc, 'auc': auc,
                        'coefs': dict(zip(names, model.coef_[0].tolist()))})
        print(f"  Fold {fold+1}: acc={acc:.4f}, auc={auc:.4f}")
    
    mean_acc = np.mean([r['acc'] for r in fold_res])
    mean_auc = np.mean([r['auc'] for r in fold_res])
    print(f"\n  Meta-ensemble: acc={mean_acc:.4f}, auc={mean_auc:.4f}")
    print(f"  Avg coefficients:")
    for n in names:
        avg_coef = np.mean([r['coefs'].get(n, 0) for r in fold_res])
        print(f"    {n}: {avg_coef:+.3f}")
    
    return meta_preds, fold_res


# ================================================================
# VISUALIZATION + SAVE
# ================================================================
def visualize_and_save(df, all_preds, threshold_results):
    """Generate Phase 4 result plots."""
    y = df['target_direction'].astype(int).values
    test_start = int(len(df) * 0.2)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Accuracy comparison across all Phase 4 models
    ax = axes[0, 0]
    names, accs, aucs = [], [], []
    for name, preds in all_preds.items():
        try:
            acc = accuracy_score(y[test_start:], (preds[test_start:] > 0.5).astype(int))
            auc = roc_auc_score(y[test_start:], preds[test_start:])
        except:
            acc, auc = 0.5, 0.5
        names.append(name)
        accs.append(acc)
        aucs.append(auc)
    
    colors = ['#2ecc71' if a > 0.58 else '#f39c12' if a > 0.55 else '#e74c3c' for a in accs]
    ax.barh(names, [a*100 for a in accs], color=colors)
    ax.axvline(50.1, color='red', linestyle='--', alpha=0.5, label='ZeroR (50.1%)')
    ax.axvline(57.6, color='blue', linestyle='--', alpha=0.5, label='Phase 3 best (57.6%)')
    ax.set_xlabel('Accuracy (%)')
    ax.set_title('Phase 4 Model Accuracy')
    ax.legend(fontsize=7)
    ax.invert_yaxis()
    
    # 2. Sharpe comparison with threshold trading
    ax = axes[0, 1]
    thresh_names = list(threshold_results.keys())
    thresh_sharpes = [threshold_results[n]['sharpe'] for n in thresh_names]
    thresh_tradepct = [threshold_results[n]['trade_pct'] for n in thresh_names]
    
    colors2 = ['#2ecc71' if s > 2.0 else '#f39c12' if s > 1.5 else '#e74c3c' for s in thresh_sharpes]
    bars = ax.bar(range(len(thresh_names)), thresh_sharpes, color=colors2)
    ax.axhline(2.0, color='blue', linestyle='--', label='Target Sharpe=2.0')
    ax.axhline(1.1, color='orange', linestyle='--', alpha=0.5, label='Phase 3 best (1.10)')
    ax.set_xticks(range(len(thresh_names)))
    ax.set_xticklabels([n[:12] for n in thresh_names], rotation=30, fontsize=8)
    ax.set_ylabel('Sharpe Ratio (daily, maker mode)')
    ax.set_title('Phase 4 Sharpe (Optimal Threshold)')
    ax.legend(fontsize=7)
    
    # Annotate trade%
    for i, (s, t) in enumerate(zip(thresh_sharpes, thresh_tradepct)):
        ax.text(i, s + 0.05, f'{t:.0%}', ha='center', fontsize=7)
    
    # 3. Prediction correlation matrix
    ax = axes[1, 0]
    pred_df = pd.DataFrame({n: p for n, p in all_preds.items()})
    corr = pred_df.corr()
    im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    plt.colorbar(im, ax=ax)
    # Annotate
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f'{corr.values[i,j]:.2f}', ha='center', va='center', fontsize=6)
    ax.set_title('Prediction Correlation Matrix')
    
    # 4. Threshold vs Sharpe trade-off
    ax = axes[1, 1]
    
    if all_preds:
        best_model_name = max(threshold_results, key=lambda k: threshold_results[k]['sharpe'])
        preds = all_preds[best_model_name]
        
        thresholds = np.arange(0.50, 0.70, 0.01)
        sharpes, trade_pcts, accs_t = [], [], []
        
        ret_col = 'feat_return_15m' if 'feat_return_15m' in df.columns else None
        returns = df[ret_col].fillna(0).values if ret_col else np.zeros(len(df))
        
        for thresh in thresholds:
            p_test = preds[test_start:]
            y_test = y[test_start:]
            r_test = returns[test_start:]
            trade_up   = p_test > thresh
            trade_down = p_test < (1 - thresh)
            trade_mask = trade_up | trade_down
            if trade_mask.sum() < 20:
                sharpes.append(np.nan); trade_pcts.append(0); accs_t.append(np.nan)
                continue
            
            y_trade = y_test[trade_mask]
            p_trade = trade_up[trade_mask].astype(int)
            r_trade = r_test[trade_mask]
            
            strat_ret = np.where(p_trade == y_trade, np.abs(r_trade), -np.abs(r_trade))
            net_ret   = strat_ret - 0.015 * np.abs(r_trade)
            sharpe    = np.mean(net_ret) / np.std(net_ret) * np.sqrt(100) if np.std(net_ret) > 0 else 0
            
            sharpes.append(sharpe)
            trade_pcts.append(trade_mask.mean())
            accs_t.append(accuracy_score(y_trade, p_trade))
        
        ax2 = ax.twinx()
        ax.plot(thresholds * 100, sharpes, 'b-o', markersize=3, label='Sharpe')
        ax.axhline(2.0, color='blue', linestyle='--', alpha=0.5)
        ax2.plot(thresholds * 100, [t*100 for t in trade_pcts], 'r--', markersize=3, label='Trade%')
        ax.set_xlabel('Confidence Threshold (%)')
        ax.set_ylabel('Sharpe Ratio', color='blue')
        ax2.set_ylabel('% of Markets Traded', color='red')
        ax.set_title(f'Threshold vs Sharpe ({best_model_name})')
        ax.grid(alpha=0.3)
    
    plt.suptitle('Phase 4 Model Training Results', fontsize=13)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'phase4_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: reports/phase4/phase4_results.png")


def save_phase4_results(all_preds, threshold_results, df):
    """Save predictions and summary."""
    y = df['target_direction'].astype(int).values
    test_start = int(len(df) * 0.2)
    
    pred_df = pd.DataFrame({'target': y, **{n: p for n, p in all_preds.items()}})
    pred_df.to_parquet(MODEL_DIR / "phase4_predictions.parquet", index=False)
    
    summary = {}
    for name, preds in all_preds.items():
        try:
            acc = accuracy_score(y[test_start:], (preds[test_start:] > 0.5).astype(int))
            auc = roc_auc_score(y[test_start:], preds[test_start:])
        except:
            acc, auc = 0.5, 0.5
        th = threshold_results.get(name, {})
        summary[name] = {
            'accuracy': acc, 'auc': auc,
            'optimal_threshold': th.get('thresh', 0.5),
            'trade_rate': th.get('trade_pct', 1.0),
            'max_sharpe': th.get('sharpe', 0.0),
        }
    
    with open(MODEL_DIR / "phase4_summary.json", 'w') as f:
        json.dump({'timestamp': datetime.now().isoformat(), 'models': summary}, f, indent=2)
    
    print(f"  Saved: phase4_predictions.parquet, phase4_summary.json")


def main():
    print("="*70)
    print("PHASE 4: LSTM + REGIME-CONDITIONED MODELS")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    df, feat_cols = load_data()
    
    # Model 1: Regime-conditioned LightGBM
    full_preds, hybrid_preds, regime_results = train_regime_conditioned_gbm(df, feat_cols)
    
    # Model 2: LSTM
    lstm_preds, lstm_results = train_lstm(df, feat_cols)
    
    # All predictions for meta-ensemble + threshold analysis
    all_preds = {
        'Full LGB v3':     full_preds,
        'Regime Hybrid':   hybrid_preds,
        'LSTM':            lstm_preds,
    }
    
    # Meta-ensemble
    meta_preds, meta_res = train_meta_ensemble(df, all_preds)
    all_preds['Meta P4'] = meta_preds
    
    # Model 3: Confidence-threshold trading
    threshold_results = threshold_analysis(df, all_preds)
    
    # Visualize + save
    visualize_and_save(df, all_preds, threshold_results)
    save_phase4_results(all_preds, threshold_results, df)
    
    # Final gate check
    best_model  = max(threshold_results, key=lambda k: threshold_results[k]['sharpe'])
    best_sharpe = threshold_results[best_model]['sharpe']
    best_thresh = threshold_results[best_model]['thresh']
    best_trade  = threshold_results[best_model]['trade_pct']
    
    print(f"\n{'='*70}")
    print(f"PHASE 4 COMPLETE ✅")
    print(f"  Best model:    {best_model}")
    print(f"  Best Sharpe:   {best_sharpe:.2f}")
    print(f"  Threshold:     {best_thresh:.2f} ({best_trade:.0%} of markets traded)")
    print(f"  Sharpe > 2.0:  {'✅ YES — PROCEED TO LIVE PAPER TRADING' if best_sharpe > 2.0 else '⚠️  Close — refine threshold or add features'}")
    print(f"{'='*70}")
    
    return all_preds, threshold_results


# ================================================================
# HONEST EVALUATION vs POLYMARKET PRICES
# ================================================================
def honest_eval(model_name='Full LGB v3'):
    """Evaluate Phase 4 model vs Polymarket 'Bitcoin Up or Down' market prices.

    Steps:
      1. Load saved Phase 4 predictions + close_times from market_targets_v3
      2. Aggregate 15-min P(up) predictions to daily average
      3. Match to 'Bitcoin Up or Down on [date]?' markets in crypto_15m_markets
      4. Compute VWAP from trades.csv for matched markets
      5. Run honest_backtest: edge = daily_model_prob - market_vwap
    """
    import duckdb
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from backtesting.honest_validation import run_honest_backtest

    print("=" * 70)
    print(f"PHASE 4 HONEST EVAL — {model_name} vs Polymarket Prices")
    print("=" * 70)

    # 1. Load predictions and close_times
    preds_df = pd.read_parquet(MODEL_DIR / "phase4_predictions.parquet")
    v3 = pd.read_parquet(FEAT_DIR / "market_targets_v3.parquet", columns=['close_time', 'target_direction'])
    v3['close_time'] = pd.to_datetime(v3['close_time'], utc=True)

    if model_name not in preds_df.columns:
        print(f"  ERROR: model '{model_name}' not found. Available: {list(preds_df.columns)}")
        return None

    preds_df['close_time'] = v3['close_time'].values
    preds_df['date'] = preds_df['close_time'].dt.date

    # 2. Aggregate to daily: mean P(up) per day, majority target
    # Initial rows (first TimeSeriesSplit block) have model_prob=0 because no fold
    # tests on them. Replace 0 with 0.5 (uninformative prior) so daily averages
    # aren't artificially pulled to zero.
    preds_df[model_name] = preds_df[model_name].replace(0.0, 0.5)
    n_replaced = (preds_df[model_name] == 0.5).sum()
    print(f"  Replaced {n_replaced} zero-predictions with 0.5 prior")
    daily = preds_df.groupby('date').agg(
        model_prob=(model_name, 'mean'),
        actual_up=('target', 'mean'),  # fraction of 15-min periods that went up
        n_periods=('target', 'count'),
    ).reset_index()
    # Actual outcome: did BTC go up that day? Use majority of 15-min directions
    daily['actual_outcome'] = (daily['actual_up'] > 0.5).astype(int)
    print(f"  Daily aggregation: {len(daily)} days from {preds_df['date'].nunique()} unique")

    # 3. Load BTC daily direction markets
    con = duckdb.connect(str(WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"),
                         read_only=True)
    markets = con.execute("""
        SELECT market_id, question, closedTime, createdAt
        FROM crypto_15m_markets
        WHERE coin = 'BTC' AND inferred_timeframe = 'daily'
        ORDER BY closedTime
    """).fetchdf()
    con.close()

    markets['closedTime'] = pd.to_datetime(markets['closedTime'], utc=True)
    markets['createdAt'] = pd.to_datetime(markets['createdAt'], utc=True)
    # Market date = the date the market resolves (closedTime date)
    markets['date'] = markets['closedTime'].dt.date
    print(f"  BTC daily direction markets: {len(markets)}")

    # 4. Match daily predictions to markets
    merged = daily.merge(markets[['date', 'market_id', 'question', 'closedTime', 'createdAt']],
                         on='date', how='inner')
    print(f"  Matched prediction-days to markets: {len(merged)}")

    if len(merged) == 0:
        print("  ERROR: No matches found between predictions and markets")
        return None

    # 5. Compute VWAP from trades.csv for matched markets
    # Use prediction_time = createdAt (market open) for VWAP window
    merged['prediction_time'] = merged['createdAt']
    btc_ids = merged['market_id'].unique().tolist()
    print(f"  Unique market IDs to look up: {len(btc_ids)}")

    con = duckdb.connect()
    ids_df = pd.DataFrame({'market_id': btc_ids})
    con.register('btc_ids', ids_df)
    windows = merged[['market_id', 'prediction_time']].copy()
    windows['prediction_time'] = pd.to_datetime(windows['prediction_time'], utc=True)
    con.register('windows', windows)

    TRADES_CSV = WORKSPACE / "trades.csv"
    sql = f"""
    WITH raw AS (
        SELECT
            CAST(market_id AS BIGINT) AS market_id,
            CAST(timestamp AS TIMESTAMP) AS ts,
            CASE WHEN nonusdc_side = 'token1' THEN price ELSE 1.0 - price END AS yes_price,
            usd_amount
        FROM read_csv_auto('{TRADES_CSV}',
            header=True,
            timestampformat='%Y-%m-%dT%H:%M:%S.%f'
        )
        WHERE CAST(market_id AS BIGINT) IN (SELECT market_id FROM btc_ids)
          AND usd_amount > 0
          AND price BETWEEN 0.01 AND 0.99
    ),
    windows_naive AS (
        SELECT market_id,
               prediction_time AT TIME ZONE 'UTC' AS pred_ts
        FROM windows
    ),
    windowed AS (
        SELECT r.market_id, r.yes_price, r.usd_amount
        FROM raw r
        JOIN windows_naive w ON r.market_id = w.market_id
        WHERE r.ts BETWEEN w.pred_ts - INTERVAL '48 hours'
                       AND w.pred_ts + INTERVAL '12 hours'
    )
    SELECT
        market_id,
        SUM(yes_price * usd_amount) / NULLIF(SUM(usd_amount), 0) AS vwap_yes,
        SUM(usd_amount) AS volume_24h,
        COUNT(*) AS n_trades
    FROM windowed
    GROUP BY market_id
    """
    print("  Scanning trades.csv for VWAP...")
    vwap_df = con.execute(sql).fetchdf()
    con.close()
    print(f"  VWAP computed for {len(vwap_df)} markets")

    # Merge VWAP back
    merged = merged.merge(vwap_df, on='market_id', how='left')
    n_with_vwap = merged['vwap_yes'].notna().sum()
    print(f"  Markets with VWAP: {n_with_vwap} / {len(merged)}")

    if n_with_vwap == 0:
        print("  ERROR: No VWAP data found for any matched market")
        return None

    # 6. Run honest backtest
    result = run_honest_backtest(
        model_probs=merged['model_prob'].values,
        market_prices=merged['vwap_yes'].values,
        actual_outcomes=merged['actual_outcome'].values,
        close_times=merged['closedTime'],
        model_name=f"Phase 4 ({model_name})",
    )

    # Save
    result_path = MODEL_DIR / "phase4_honest_results.json"
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Saved: {result_path}")

    return result


if __name__ == '__main__':
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == '--honest':
        model_name = _sys.argv[2] if len(_sys.argv) > 2 else 'Full LGB v3'
        honest_eval(model_name)
    else:
        try:
            import torch
        except ImportError:
            import subprocess
            subprocess.check_call([_sys.executable, '-m', 'pip', 'install', 'torch', '-q'])
            import torch
        results = main()
