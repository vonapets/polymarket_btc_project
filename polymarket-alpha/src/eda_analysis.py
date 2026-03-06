#!/usr/bin/env python3
"""Phase 2: Exploratory Data Analysis + ZeroR Baseline

Generates:
1. Feature correlation with target direction
2. Feature importance ranking (mutual information)
3. Distribution analysis per feature tier
4. ZeroR baseline evaluation
5. Quick logistic regression baseline with ablation study
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEATURES_DIR = WORKSPACE / "polymarket-alpha" / "data" / "features"
REPORT_DIR = WORKSPACE / "polymarket-alpha" / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Feature categories
PRIMARY_FEATURES = [
    'feat_taker_buy_ratio', 'feat_taker_buy_ratio_5m', 'feat_taker_buy_ratio_15m',
    'feat_taker_buy_ratio_60m', 'feat_taker_imbalance', 'feat_taker_imbalance_5m',
    'feat_taker_imbalance_15m', 'feat_taker_imbalance_60m',
    'feat_funding_rate', 'feat_funding_rate_zscore',
    'feat_basis_spread', 'feat_basis_spread_5m', 'feat_basis_spread_15m',
    'feat_volume_surge', 'feat_trade_intensity',
    'feat_cum_signed_vol_15m', 'feat_cum_signed_vol_1h',
]

SECONDARY_FEATURES = [
    'feat_rv_5m', 'feat_rv_15m', 'feat_rv_30m', 'feat_rv_1h', 'feat_rv_4h',
    'feat_rv_ratio_5m_1h', 'feat_rv_ratio_15m_4h',
    'feat_gk_vol_15m', 'feat_gk_vol_1h', 'feat_gk_vol_4h',
    'feat_yz_vol_1h', 'feat_yz_vol_4h',
    'feat_garch_cond_vol', 'feat_garch_std_resid', 'feat_vol_of_vol',
]

TERTIARY_FEATURES = [
    'feat_return_1m', 'feat_return_5m', 'feat_return_15m', 'feat_return_1h',
    'feat_rsi_14', 'feat_rsi_28',
    'feat_bb_width_20', 'feat_bb_width_60', 'feat_bb_position_20', 'feat_bb_position_60',
    'feat_ma_cross_5_20', 'feat_ma_cross_10_50', 'feat_ma_cross_20_100',
    'feat_hl_range', 'feat_hl_range_15m',
    'feat_price_accel', 'feat_price_accel_5m',
]


def load_data():
    """Load market-aligned feature dataset."""
    path = FEATURES_DIR / "market_targets.parquet"
    df = pd.read_parquet(path)
    print(f"Loaded {len(df):,} samples")
    print(f"Date range: {df['close_time'].min()} to {df['close_time'].max()}")
    print(f"Target: Up={df['target_direction'].sum():,} ({df['target_direction'].mean():.1%}), "
          f"Down={len(df)-df['target_direction'].sum():,}")
    return df


def eda_target_analysis(df):
    """Analyze target distribution."""
    print("\n" + "="*60)
    print("1. TARGET ANALYSIS")
    print("="*60)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Direction balance
    df['target_direction'].value_counts().plot.bar(ax=axes[0], color=['#e74c3c', '#2ecc71'])
    axes[0].set_title('Direction Balance')
    axes[0].set_xticklabels(['Down (0)', 'Up (1)'], rotation=0)
    
    # Return distribution
    df['target_return'].hist(bins=100, ax=axes[1], color='#3498db', alpha=0.7)
    axes[1].set_title('Return Distribution')
    axes[1].axvline(0, color='red', linestyle='--')
    axes[1].set_xlabel('15-min Return')
    
    # Direction over time (rolling 100-market accuracy)
    df_sorted = df.sort_values('close_time')
    rolling_up = df_sorted['target_direction'].rolling(200, min_periods=50).mean()
    axes[2].plot(df_sorted['close_time'], rolling_up, color='#2ecc71', alpha=0.7)
    axes[2].axhline(0.5, color='red', linestyle='--', label='ZeroR (50%)')
    axes[2].set_title('Rolling Up % (200-market window)')
    axes[2].set_ylabel('% Up')
    axes[2].legend()
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'target_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved target_analysis.png")
    
    # Return stats by direction
    for d in [0, 1]:
        subset = df[df['target_direction'] == d]['target_return']
        label = 'Up' if d else 'Down'
        print(f"  {label}: mean={subset.mean():.4%}, std={subset.std():.4%}, "
              f"median={subset.median():.4%}")


def eda_feature_importance(df):
    """Rank features by mutual information with target."""
    print("\n" + "="*60)
    print("2. FEATURE IMPORTANCE (Mutual Information)")
    print("="*60)
    
    all_features = PRIMARY_FEATURES + SECONDARY_FEATURES + TERTIARY_FEATURES
    available = [f for f in all_features if f in df.columns]
    
    X = df[available].copy()
    y = df['target_direction'].copy()
    
    # Handle NaN/inf
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    # Mutual information
    mi = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
    mi_df = pd.DataFrame({'feature': available, 'mi_score': mi})
    mi_df['tier'] = mi_df['feature'].apply(lambda f: 
        'PRIMARY' if f in PRIMARY_FEATURES else 
        'SECONDARY' if f in SECONDARY_FEATURES else 'TERTIARY')
    mi_df = mi_df.sort_values('mi_score', ascending=False)
    
    # Print top features
    print(f"\n  Top 20 features by mutual information:")
    for i, row in mi_df.head(20).iterrows():
        bar = '█' * int(row['mi_score'] * 500)
        print(f"    {row['tier']:<10} {row['feature'][5:]:<30} {row['mi_score']:.4f} {bar}")
    
    # Average MI by tier
    print(f"\n  Average MI by tier:")
    for tier in ['PRIMARY', 'SECONDARY', 'TERTIARY']:
        avg = mi_df[mi_df['tier'] == tier]['mi_score'].mean()
        print(f"    {tier:<12} {avg:.4f}")
    
    # Visualization
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = {'PRIMARY': '#e74c3c', 'SECONDARY': '#f39c12', 'TERTIARY': '#3498db'}
    
    top_30 = mi_df.head(30)
    bars = ax.barh(range(len(top_30)), top_30['mi_score'], 
                   color=[colors[t] for t in top_30['tier']])
    ax.set_yticks(range(len(top_30)))
    ax.set_yticklabels([f.replace('feat_', '') for f in top_30['feature']], fontsize=8)
    ax.set_xlabel('Mutual Information Score')
    ax.set_title('Feature Importance (Mutual Information with Target Direction)')
    ax.invert_yaxis()
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[t], label=t) for t in ['PRIMARY', 'SECONDARY', 'TERTIARY']]
    ax.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved feature_importance.png")
    
    return mi_df


def eda_correlation_matrix(df):
    """Feature correlation heatmap."""
    print("\n" + "="*60)
    print("3. CORRELATION ANALYSIS")
    print("="*60)
    
    # Top features only for readability
    key_features = [
        'feat_taker_buy_ratio_15m', 'feat_taker_imbalance_15m',
        'feat_funding_rate_zscore', 'feat_basis_spread',
        'feat_volume_surge', 'feat_trade_intensity',
        'feat_cum_signed_vol_15m',
        'feat_rv_15m', 'feat_rv_1h', 'feat_garch_cond_vol',
        'feat_gk_vol_1h', 'feat_yz_vol_1h', 'feat_vol_of_vol',
        'feat_return_15m', 'feat_rsi_14', 'feat_bb_position_20',
        'feat_ma_cross_5_20', 'feat_hl_range_15m',
        'target_direction',
    ]
    available = [f for f in key_features if f in df.columns]
    
    corr = df[available].replace([np.inf, -np.inf], np.nan).corr()
    
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                xticklabels=[f.replace('feat_', '') for f in available],
                yticklabels=[f.replace('feat_', '') for f in available],
                annot_kws={'size': 7})
    ax.set_title('Feature Correlation Matrix (Key Features)')
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved correlation_matrix.png")
    
    # Print correlations with target
    target_corr = corr['target_direction'].drop('target_direction').sort_values(key=abs, ascending=False)
    print(f"\n  Feature correlations with target_direction:")
    for feat, c in target_corr.items():
        sign = '+' if c > 0 else '-'
        bar = '█' * int(abs(c) * 100)
        print(f"    {sign}{abs(c):.4f}  {feat.replace('feat_', ''):<30}  {bar}")


def eda_baseline_models(df):
    """ZeroR baseline + logistic regression with ablation study."""
    print("\n" + "="*60)
    print("4. BASELINE MODEL EVALUATION")
    print("="*60)
    
    all_features = PRIMARY_FEATURES + SECONDARY_FEATURES + TERTIARY_FEATURES
    available = [f for f in all_features if f in df.columns]
    
    # Prepare data
    df_sorted = df.sort_values('close_time').copy()
    X = df_sorted[available].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df_sorted['target_direction']
    
    # Time series split (walk-forward)
    tscv = TimeSeriesSplit(n_splits=5)
    
    results = {}
    
    # A. ZeroR baseline (always predict majority class)
    zeror_acc = max(y.mean(), 1 - y.mean())
    results['ZeroR (majority)'] = {'accuracy': zeror_acc, 'auc': 0.5}
    print(f"\n  ZeroR baseline: {zeror_acc:.4f} ({zeror_acc:.1%})")
    
    # B. Random baseline
    results['Random (50/50)'] = {'accuracy': 0.5, 'auc': 0.5}
    
    # C. Feature tier ablation study
    feature_sets = {
        'ALL features (55)': available,
        'PRIMARY only (order flow)': [f for f in available if f in PRIMARY_FEATURES],
        'SECONDARY only (volatility)': [f for f in available if f in SECONDARY_FEATURES],
        'TERTIARY only (price)': [f for f in available if f in TERTIARY_FEATURES],
        'PRIMARY + SECONDARY': [f for f in available if f in PRIMARY_FEATURES + SECONDARY_FEATURES],
        'NO PRIMARY (ablation)': [f for f in available if f not in PRIMARY_FEATURES],
    }
    
    scaler = StandardScaler()
    
    for name, features in feature_sets.items():
        if not features:
            continue
        
        accs, aucs = [], []
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx][features], X.iloc[test_idx][features]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = LogisticRegression(max_iter=500, C=0.1, penalty='l2')
            model.fit(X_train_scaled, y_train)
            
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            
            accs.append(accuracy_score(y_test, y_pred))
            try:
                aucs.append(roc_auc_score(y_test, y_prob))
            except:
                aucs.append(0.5)
        
        results[name] = {
            'accuracy': np.mean(accs),
            'accuracy_std': np.std(accs),
            'auc': np.mean(aucs),
            'auc_std': np.std(aucs),
            'n_features': len(features),
        }
    
    # Print results
    print(f"\n  {'Model':<35} {'Accuracy':>10} {'AUC':>10} {'N_feat':>8}")
    print(f"  {'-'*65}")
    for name, r in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        acc = r['accuracy']
        auc = r['auc']
        n = r.get('n_features', '-')
        std_acc = r.get('accuracy_std', 0)
        std_auc = r.get('auc_std', 0)
        
        marker = '★' if acc > zeror_acc + 0.005 else ' '
        print(f"  {marker} {name:<33} {acc:.4f}±{std_acc:.3f} {auc:.4f}±{std_auc:.3f} {n:>6}")
    
    # Ablation: contribution of ORDER FLOW
    all_acc = results.get('ALL features (55)', {}).get('accuracy', 0.5)
    no_primary_acc = results.get('NO PRIMARY (ablation)', {}).get('accuracy', 0.5)
    primary_contribution = all_acc - no_primary_acc
    print(f"\n  ★ Order Flow contribution: {primary_contribution:+.4f} accuracy "
          f"({primary_contribution/all_acc*100:+.1f}% relative)")
    
    primary_only_acc = results.get('PRIMARY only (order flow)', {}).get('accuracy', 0.5)
    print(f"  ★ PRIMARY alone vs ZeroR: {primary_only_acc - zeror_acc:+.4f} "
          f"({'BEATS' if primary_only_acc > zeror_acc else 'BELOW'} ZeroR)")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy comparison
    model_names = list(results.keys())
    accs = [results[n]['accuracy'] for n in model_names]
    colors = ['#e74c3c' if 'PRIMARY' in n.upper() else '#3498db' if 'SECONDARY' in n.upper() 
              else '#2ecc71' if 'TERTIARY' in n.upper() else '#95a5a6' for n in model_names]
    
    sorted_idx = np.argsort(accs)[::-1]
    ax = axes[0]
    bars = ax.barh(range(len(model_names)), [accs[i] for i in sorted_idx],
                   color=[colors[i] for i in sorted_idx])
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels([model_names[i] for i in sorted_idx], fontsize=8)
    ax.axvline(zeror_acc, color='red', linestyle='--', label=f'ZeroR ({zeror_acc:.3f})')
    ax.set_xlabel('Accuracy')
    ax.set_title('Model Accuracy Comparison')
    ax.legend()
    ax.invert_yaxis()
    
    # AUC comparison
    aucs_vals = [results[n]['auc'] for n in model_names]
    ax2 = axes[1]
    bars2 = ax2.barh(range(len(model_names)), [aucs_vals[i] for i in sorted_idx],
                     color=[colors[i] for i in sorted_idx])
    ax2.set_yticks(range(len(model_names)))
    ax2.set_yticklabels([model_names[i] for i in sorted_idx], fontsize=8)
    ax2.axvline(0.5, color='red', linestyle='--', label='Random (0.5)')
    ax2.set_xlabel('AUC-ROC')
    ax2.set_title('Model AUC Comparison')
    ax2.legend()
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'baseline_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved baseline_comparison.png")
    
    return results


def eda_feature_distributions(df):
    """Plot feature distributions by target class."""
    print("\n" + "="*60)
    print("5. FEATURE DISTRIBUTIONS BY TARGET")
    print("="*60)
    
    key_features = [
        ('feat_taker_buy_ratio_15m', 'PRIMARY'),
        ('feat_taker_imbalance_15m', 'PRIMARY'),
        ('feat_funding_rate_zscore', 'PRIMARY'),
        ('feat_basis_spread', 'PRIMARY'),
        ('feat_volume_surge', 'PRIMARY'),
        ('feat_rv_15m', 'SECONDARY'),
        ('feat_garch_cond_vol', 'SECONDARY'),
        ('feat_return_15m', 'TERTIARY'),
        ('feat_rsi_14', 'TERTIARY'),
    ]
    
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, (feat, tier) in enumerate(key_features):
        if feat not in df.columns or i >= len(axes):
            continue
        
        ax = axes[i]
        up = df[df['target_direction'] == 1][feat].dropna()
        down = df[df['target_direction'] == 0][feat].dropna()
        
        # Clip extremes for visualization
        p1, p99 = df[feat].quantile(0.01), df[feat].quantile(0.99)
        up_clip = up.clip(p1, p99)
        down_clip = down.clip(p1, p99)
        
        ax.hist(up_clip, bins=50, alpha=0.5, color='#2ecc71', label='Up', density=True)
        ax.hist(down_clip, bins=50, alpha=0.5, color='#e74c3c', label='Down', density=True)
        ax.set_title(f'{feat.replace("feat_", "")} [{tier}]', fontsize=9)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
    
    plt.suptitle('Feature Distributions by Target Direction', fontsize=13)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'feature_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved feature_distributions.png")


def main():
    print("="*60)
    print("PHASE 2: EXPLORATORY DATA ANALYSIS")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*60)
    
    df = load_data()
    
    eda_target_analysis(df)
    mi_df = eda_feature_importance(df)
    eda_correlation_matrix(df)
    eda_feature_distributions(df)
    results = eda_baseline_models(df)
    
    print(f"\n{'='*60}")
    print(f"EDA COMPLETE — All plots saved to {REPORT_DIR}")
    print(f"{'='*60}")
    
    return mi_df, results


if __name__ == '__main__':
    mi_df, results = main()
