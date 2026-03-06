#!/usr/bin/env python3
"""Phase 2.5: Profitability Reality Check + Mean-Reversion + Volatility Deep Dive

GATE CHECK: Is 58.1% accuracy tradeable after costs?
DEEP DIVE: What drives the edge? Mean-reversion or volatility structure?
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
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

WORKSPACE = Path.home() / "Desktop/OPUS 4.6 polymarket "
FEATURES_DIR = WORKSPACE / "polymarket-alpha" / "data" / "features"
REPORT_DIR = WORKSPACE / "polymarket-alpha" / "reports"
EDA_DIR = REPORT_DIR / "eda_v2"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# ================================================================
# TASK 1: PROFITABILITY REALITY CHECK
# ================================================================
def profitability_analysis(df):
    """Calculate break-even accuracy, expected Sharpe, and sensitivity."""
    print("\n" + "="*70)
    print("TASK 1: PROFITABILITY REALITY CHECK")
    print("="*70)
    
    # Polymarket bracket market economics:
    # - Binary outcome: Up or Down
    # - Buy share at some price (e.g., 50c for 50/50), win $1 if correct
    # - Taker fee: ~2% on crypto markets (0% on non-crypto)
    # - Maker rebate: partial refund on limit orders
    # - Builder Program: gasless transactions
    
    # Scenario 1: Market-price entry (50/50 market, shares at ~50c)
    # Payoff = $1 if correct, $0 if wrong. Cost = share_price.
    # At 50c entry: Win = +$0.50, Lose = -$0.50 (before fees)
    
    results = {}
    
    # Cost scenarios
    scenarios = {
        'No fees': {'entry_fee': 0.00, 'exit_fee': 0.00},
        'Taker both sides (2%)': {'entry_fee': 0.02, 'exit_fee': 0.02},
        'Maker entry, taker exit': {'entry_fee': -0.005, 'exit_fee': 0.02},
        'Builder + Maker': {'entry_fee': -0.005, 'exit_fee': 0.005},
    }
    
    # Share price assumption: market is 50/50, so fair price = 50c
    # But we buy at market: slightly worse than 50c
    share_prices = [0.50, 0.52, 0.48]  # fair, slightly overpay, slightly underpay
    
    print("\n  ═══ BREAK-EVEN ANALYSIS ═══")
    print(f"\n  Assumption: Binary bracket market, buy shares, hold to resolution")
    print(f"  Win = $1.00 - entry_cost, Lose = -entry_cost")
    
    for scenario_name, fees in scenarios.items():
        entry_fee_pct = fees['entry_fee']
        exit_fee_pct = fees['exit_fee']
        
        # At 50c share price:
        share_price = 0.50
        entry_cost = share_price * (1 + entry_fee_pct)
        win_payout = 1.0 * (1 - exit_fee_pct) - entry_cost
        lose_payout = -entry_cost
        
        # Break-even: p * win + (1-p) * lose = 0
        # p * win + lose - p * lose = 0
        # p * (win - lose) = -lose
        # p = -lose / (win - lose) = entry_cost / (win_payout + entry_cost)
        breakeven_acc = entry_cost / (win_payout + entry_cost)
        
        # Expected value at different accuracies
        for acc in [0.508, 0.557, 0.581, 0.60, 0.65]:
            ev = acc * win_payout + (1 - acc) * lose_payout
            results[(scenario_name, acc)] = {
                'ev_per_trade': ev,
                'breakeven': breakeven_acc,
                'win_payout': win_payout,
                'lose_payout': lose_payout,
                'entry_cost': entry_cost,
            }
        
        print(f"\n  {scenario_name}:")
        print(f"    Entry cost: ${entry_cost:.4f}, Win: +${win_payout:.4f}, Lose: -${abs(lose_payout):.4f}")
        print(f"    Break-even accuracy: {breakeven_acc:.1%}")
        print(f"    EV at 50.8% (PRIMARY only): ${results[(scenario_name, 0.508)]['ev_per_trade']:+.4f}/trade")
        print(f"    EV at 55.7% (SECONDARY):    ${results[(scenario_name, 0.557)]['ev_per_trade']:+.4f}/trade")
        print(f"    EV at 58.1% (best model):   ${results[(scenario_name, 0.581)]['ev_per_trade']:+.4f}/trade")
    
    # Sharpe ratio calculation
    print("\n  ═══ SHARPE RATIO ANALYSIS ═══")
    
    # Use actual return data
    returns = df['target_return'].values
    direction = df['target_direction'].values
    
    # Simulate strategy returns at different accuracy levels
    for acc_label, acc in [('58.1% model', 0.581), ('55.7% vol-only', 0.557)]:
        # Simulate: correct predictions earn the return, wrong ones lose it
        np.random.seed(42)
        n_trades = len(returns)
        correct_mask = np.random.random(n_trades) < acc
        
        # Strategy return per trade
        strategy_returns = np.where(correct_mask, np.abs(returns), -np.abs(returns))
        
        # Apply transaction costs (taker both sides)
        round_trip_cost = 0.04  # 4% round trip
        net_returns = strategy_returns - round_trip_cost * np.abs(returns)
        
        # With maker mode (lower costs)
        maker_cost = 0.015  # 1.5% round trip builder+maker
        net_returns_maker = strategy_returns - maker_cost * np.abs(returns)
        
        # Sharpe (annualized assuming ~100 trades/day, 365 days)
        trades_per_year = 100 * 365
        daily_trades = 100
        
        sharpe_taker = np.mean(net_returns) / np.std(net_returns) * np.sqrt(daily_trades) if np.std(net_returns) > 0 else 0
        sharpe_maker = np.mean(net_returns_maker) / np.std(net_returns_maker) * np.sqrt(daily_trades) if np.std(net_returns_maker) > 0 else 0
        
        annual_return_taker = np.mean(net_returns) * trades_per_year
        annual_return_maker = np.mean(net_returns_maker) * trades_per_year
        
        print(f"\n  {acc_label} ({n_trades:,} trades, ~100/day):")
        print(f"    Taker mode:  Sharpe={sharpe_taker:.2f}, Annual return={annual_return_taker:+.1%}")
        print(f"    Maker mode:  Sharpe={sharpe_maker:.2f}, Annual return={annual_return_maker:+.1%}")
    
    # Sensitivity curve
    print("\n  ═══ SENSITIVITY ANALYSIS ═══")
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    accuracies = np.linspace(0.50, 0.70, 50)
    
    # Plot 1: EV per trade vs accuracy
    ax = axes[0]
    for scenario_name in ['No fees', 'Taker both sides (2%)', 'Maker entry, taker exit']:
        evs = []
        fees = scenarios[scenario_name]
        share_price = 0.50
        entry_cost = share_price * (1 + fees['entry_fee'])
        win = 1.0 * (1 - fees['exit_fee']) - entry_cost
        lose = -entry_cost
        
        for a in accuracies:
            evs.append(a * win + (1-a) * lose)
        ax.plot(accuracies * 100, evs, label=scenario_name)
    
    ax.axhline(0, color='red', linestyle='--', alpha=0.5)
    ax.axvline(58.1, color='green', linestyle=':', alpha=0.5, label='Current (58.1%)')
    ax.set_xlabel('Accuracy (%)')
    ax.set_ylabel('Expected Value per Trade ($)')
    ax.set_title('EV vs Accuracy')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    
    # Plot 2: Sharpe vs accuracy
    ax = axes[1]
    sharpes_taker = []
    sharpes_maker = []
    for a in accuracies:
        np.random.seed(42)
        correct = np.random.random(len(returns)) < a
        strat = np.where(correct, np.abs(returns), -np.abs(returns))
        net_t = strat - 0.04 * np.abs(returns)
        net_m = strat - 0.015 * np.abs(returns)
        s_t = np.mean(net_t) / np.std(net_t) * np.sqrt(100) if np.std(net_t) > 0 else 0
        s_m = np.mean(net_m) / np.std(net_m) * np.sqrt(100) if np.std(net_m) > 0 else 0
        sharpes_taker.append(s_t)
        sharpes_maker.append(s_m)
    
    ax.plot(accuracies*100, sharpes_taker, label='Taker mode', color='#e74c3c')
    ax.plot(accuracies*100, sharpes_maker, label='Maker mode', color='#2ecc71')
    ax.axhline(2.0, color='blue', linestyle='--', alpha=0.5, label='Sharpe=2.0 target')
    ax.axvline(58.1, color='green', linestyle=':', alpha=0.5, label='Current (58.1%)')
    ax.set_xlabel('Accuracy (%)')
    ax.set_ylabel('Sharpe Ratio (daily)')
    ax.set_title('Sharpe vs Accuracy')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    
    # Plot 3: Annual return on $10K capital
    ax = axes[2]
    capital = 10000
    for trades_day in [20, 50, 100]:
        annual_returns = []
        for a in accuracies:
            np.random.seed(42)
            correct = np.random.random(min(1000, len(returns))) < a
            strat = np.where(correct, np.abs(returns[:len(correct)]), -np.abs(returns[:len(correct)]))
            net = strat - 0.015 * np.abs(returns[:len(correct)])
            annual = np.mean(net) * trades_day * 365 * capital
            annual_returns.append(annual)
        ax.plot(accuracies*100, annual_returns, label=f'{trades_day} trades/day')
    
    ax.axhline(0, color='red', linestyle='--', alpha=0.5)
    ax.axvline(58.1, color='green', linestyle=':', alpha=0.5)
    ax.set_xlabel('Accuracy (%)')
    ax.set_ylabel('Annual P&L ($)')
    ax.set_title('Annual Return on $10K (Maker mode)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(EDA_DIR / 'profitability_sensitivity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved profitability_sensitivity.png")
    
    return results


# ================================================================
# TASK 2: MEAN-REVERSION DEEP DIVE
# ================================================================
def mean_reversion_analysis(df):
    """Deep dive into mean-reversion signal."""
    print("\n" + "="*70)
    print("TASK 2: MEAN-REVERSION DEEP DIVE")
    print("="*70)
    
    df = df.sort_values('close_time').copy()
    
    # 1. Lag analysis
    print("\n  ═══ LAG ANALYSIS ═══")
    lag_features = ['feat_rsi_14', 'feat_return_15m', 'feat_bb_position_20', 'feat_ma_cross_5_20']
    
    lag_results = {}
    for feat in lag_features:
        if feat not in df.columns:
            continue
        correlations = []
        for lag in range(0, 6):
            if lag == 0:
                corr = df[feat].corr(df['target_direction'])
            else:
                corr = df[feat].shift(lag).corr(df['target_direction'])
            correlations.append(corr)
        lag_results[feat] = correlations
        print(f"  {feat.replace('feat_', '')}: lag0={correlations[0]:.4f}, lag1={correlations[1]:.4f}, "
              f"lag2={correlations[2]:.4f}, lag3={correlations[3]:.4f}")
    
    # 2. RSI threshold effects
    print("\n  ═══ RSI THRESHOLD EFFECTS ═══")
    if 'feat_rsi_14' in df.columns:
        rsi = df['feat_rsi_14']
        target = df['target_direction']
        
        thresholds = [
            ('RSI < 20 (extreme oversold)', rsi < 20),
            ('RSI < 30 (oversold)', rsi < 30),
            ('RSI 30-40', (rsi >= 30) & (rsi < 40)),
            ('RSI 40-60 (neutral)', (rsi >= 40) & (rsi < 60)),
            ('RSI 60-70', (rsi >= 60) & (rsi < 70)),
            ('RSI > 70 (overbought)', rsi > 70),
            ('RSI > 80 (extreme overbought)', rsi > 80),
        ]
        
        threshold_results = []
        print(f"  {'Regime':<35} {'N':>6} {'Up%':>8} {'Accuracy':>10} {'Edge':>8}")
        print(f"  {'-'*70}")
        for name, mask in thresholds:
            subset = target[mask]
            n = len(subset)
            if n < 20:
                continue
            up_pct = subset.mean()
            # Mean-reversion prediction: RSI high → predict Down, RSI low → predict Up
            if 'oversold' in name.lower() or name.startswith('RSI < '):
                pred_direction = 1  # predict Up
                acc = up_pct
            elif 'overbought' in name.lower() or name.startswith('RSI > '):
                pred_direction = 0  # predict Down
                acc = 1 - up_pct
            else:
                acc = max(up_pct, 1 - up_pct)
            
            edge = acc - 0.5
            threshold_results.append((name, n, up_pct, acc, edge))
            marker = '★' if edge > 0.05 else ' '
            print(f"  {marker}{name:<34} {n:>6,} {up_pct:>7.1%} {acc:>9.1%} {edge:>+7.1%}")
    
    # 3. Time-of-day effects
    print("\n  ═══ TIME-OF-DAY EFFECTS ═══")
    df['hour'] = pd.to_datetime(df['close_time']).dt.hour
    
    hourly_stats = df.groupby('hour').agg(
        n=('target_direction', 'count'),
        up_pct=('target_direction', 'mean'),
        avg_return=('target_return', 'mean'),
        return_std=('target_return', 'std'),
    ).reset_index()
    
    print(f"  {'Hour':>4} {'N':>6} {'Up%':>7} {'Avg Return':>12} {'Std':>10} {'Edge':>8}")
    print(f"  {'-'*52}")
    for _, row in hourly_stats.iterrows():
        edge = abs(row['up_pct'] - 0.5)
        marker = '★' if edge > 0.03 else ' '
        print(f"  {marker}{int(row['hour']):>3}h {int(row['n']):>6} {row['up_pct']:>6.1%} "
              f"{row['avg_return']:>+11.4%} {row['return_std']:>9.4%} {edge:>+7.1%}")
    
    # 4. Volatility regime interaction
    print("\n  ═══ VOLATILITY REGIME INTERACTION ═══")
    if 'feat_rv_1h' in df.columns:
        vol = df['feat_rv_1h']
        vol_q = pd.qcut(vol, 5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'], duplicates='drop')
        
        regime_stats = df.groupby(vol_q, observed=True).agg(
            n=('target_direction', 'count'),
            up_pct=('target_direction', 'mean'),
            rsi_corr=('feat_rsi_14', lambda x: x.corr(df.loc[x.index, 'target_direction'])),
        ).reset_index()
        
        print(f"  {'Vol Regime':<12} {'N':>6} {'Up%':>7} {'RSI-Target Corr':>16}")
        print(f"  {'-'*45}")
        for _, row in regime_stats.iterrows():
            print(f"  {row['feat_rv_1h']:<12} {int(row['n']):>6} {row['up_pct']:>6.1%} {row['rsi_corr']:>15.4f}")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Lag analysis plot
    ax = axes[0, 0]
    for feat, corrs in lag_results.items():
        ax.plot(range(len(corrs)), corrs, 'o-', label=feat.replace('feat_', ''), markersize=4)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Lag (market periods)')
    ax.set_ylabel('Correlation with target')
    ax.set_title('Feature-Target Correlation by Lag')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    
    # RSI threshold plot
    ax = axes[0, 1]
    if threshold_results:
        names = [t[0] for t in threshold_results]
        edges = [t[4] for t in threshold_results]
        colors = ['#2ecc71' if e > 0.03 else '#3498db' if e > 0 else '#e74c3c' for e in edges]
        ax.barh(range(len(names)), [e*100 for e in edges], color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel('Edge over 50% (%)')
        ax.set_title('Mean-Reversion Edge by RSI Threshold')
        ax.axvline(0, color='red', linestyle='--', alpha=0.5)
        ax.invert_yaxis()
    
    # Time-of-day
    ax = axes[1, 0]
    ax.bar(hourly_stats['hour'], (hourly_stats['up_pct'] - 0.5) * 100, 
           color=['#2ecc71' if x > 0.5 else '#e74c3c' for x in hourly_stats['up_pct']])
    ax.set_xlabel('Hour (UTC)')
    ax.set_ylabel('Up% deviation from 50%')
    ax.set_title('Directional Bias by Hour of Day')
    ax.axhline(0, color='gray', linestyle='--')
    
    # Vol regime
    ax = axes[1, 1]
    if 'feat_rv_1h' in df.columns:
        vol_quintile = pd.qcut(df['feat_rv_1h'], 10, labels=False, duplicates='drop')
        vol_acc = df.groupby(vol_quintile).apply(
            lambda g: g['feat_rsi_14'].corr(g['target_direction']) if len(g) > 20 else np.nan
        )
        ax.bar(vol_acc.index, vol_acc.values, color='#f39c12')
        ax.set_xlabel('Volatility Decile (0=lowest)')
        ax.set_ylabel('RSI-Target Correlation')
        ax.set_title('Mean-Reversion Strength by Vol Regime')
        ax.axhline(0, color='gray', linestyle='--')
    
    plt.suptitle('Mean-Reversion Deep Dive', fontsize=13)
    plt.tight_layout()
    plt.savefig(EDA_DIR / 'mean_reversion_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved mean_reversion_analysis.png")


# ================================================================
# TASK 3: VOLATILITY FEATURE DEEP DIVE
# ================================================================
def volatility_analysis(df):
    """Deep dive into volatility features."""
    print("\n" + "="*70)
    print("TASK 3: VOLATILITY FEATURE DEEP DIVE")
    print("="*70)
    
    vol_features = [c for c in df.columns if c.startswith('feat_') and 
                    any(v in c for v in ['rv_', 'gk_', 'yz_', 'garch_', 'vol_of'])]
    
    # 1. Individual feature importance
    print("\n  ═══ VOLATILITY FEATURE RANKING ═══")
    X = df[vol_features].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df['target_direction']
    
    mi = mutual_info_classif(X, y, random_state=42)
    mi_df = pd.DataFrame({'feature': vol_features, 'mi': mi})
    mi_df['corr'] = [df[f].corr(df['target_direction']) for f in vol_features]
    mi_df = mi_df.sort_values('mi', ascending=False)
    
    print(f"  {'Feature':<30} {'MI':>8} {'Corr':>8} {'Interpretation'}")
    print(f"  {'-'*80}")
    for _, row in mi_df.iterrows():
        interp = ''
        fname = row['feature'].replace('feat_', '')
        if abs(row['corr']) > 0.01:
            direction = 'high vol → more Down' if row['corr'] < 0 else 'high vol → more Up'
            interp = direction
        bar = '█' * int(row['mi'] * 500)
        print(f"  {fname:<30} {row['mi']:>7.4f} {row['corr']:>+7.4f}  {interp}  {bar}")
    
    # 2. HAR-RV decomposition: which horizon matters?
    print("\n  ═══ HAR-RV DECOMPOSITION ═══")
    har_features = [c for c in vol_features if 'rv_' in c and 'ratio' not in c]
    
    scaler = StandardScaler()
    tscv = TimeSeriesSplit(n_splits=5)
    
    for feat in sorted(har_features):
        accs = []
        X_single = df[[feat]].replace([np.inf, -np.inf], np.nan).fillna(0)
        for train_idx, test_idx in tscv.split(X_single):
            X_tr = scaler.fit_transform(X_single.iloc[train_idx])
            X_te = scaler.transform(X_single.iloc[test_idx])
            model = LogisticRegression(max_iter=500)
            model.fit(X_tr, y.iloc[train_idx])
            accs.append(accuracy_score(y.iloc[test_idx], model.predict(X_te)))
        
        print(f"  {feat.replace('feat_', ''):<25} single-feature accuracy: {np.mean(accs):.4f} ± {np.std(accs):.3f}")
    
    # 3. GARCH components
    print("\n  ═══ GARCH COMPONENT ANALYSIS ═══")
    garch_features = [c for c in vol_features if 'garch' in c]
    for feat in garch_features:
        accs = []
        X_single = df[[feat]].replace([np.inf, -np.inf], np.nan).fillna(0)
        for train_idx, test_idx in tscv.split(X_single):
            X_tr = scaler.fit_transform(X_single.iloc[train_idx])
            X_te = scaler.transform(X_single.iloc[test_idx])
            model = LogisticRegression(max_iter=500)
            model.fit(X_tr, y.iloc[train_idx])
            accs.append(accuracy_score(y.iloc[test_idx], model.predict(X_te)))
        print(f"  {feat.replace('feat_', ''):<25} accuracy: {np.mean(accs):.4f} ± {np.std(accs):.3f}")
    
    # 4. Volatility quintile analysis
    print("\n  ═══ VOLATILITY QUINTILE PERFORMANCE ═══")
    if 'feat_rv_1h' in df.columns:
        df['vol_quintile'] = pd.qcut(df['feat_rv_1h'], 5, labels=['Q1 (low)', 'Q2', 'Q3', 'Q4', 'Q5 (high)'], duplicates='drop')
        
        print(f"  {'Quintile':>12} {'N':>6} {'Up%':>7} {'Mean Ret':>10} {'Ret Std':>9}")
        print(f"  {'-'*48}")
        for q in ['Q1 (low)', 'Q2', 'Q3', 'Q4', 'Q5 (high)']:
            subset = df[df['vol_quintile'] == q]
            if len(subset) > 0:
                print(f"  {q:>12} {len(subset):>6} {subset['target_direction'].mean():>6.1%} "
                      f"{subset['target_return'].mean():>+9.4%} {subset['target_return'].std():>8.4%}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # MI ranking
    ax = axes[0]
    top_vol = mi_df.head(10)
    ax.barh(range(len(top_vol)), top_vol['mi'], color='#f39c12')
    ax.set_yticks(range(len(top_vol)))
    ax.set_yticklabels([f.replace('feat_', '') for f in top_vol['feature']], fontsize=8)
    ax.set_xlabel('Mutual Information')
    ax.set_title('Volatility Feature Importance')
    ax.invert_yaxis()
    
    # Correlation direction
    ax = axes[1]
    ax.barh(range(len(mi_df)), mi_df['corr'], 
            color=['#2ecc71' if c > 0 else '#e74c3c' for c in mi_df['corr']])
    ax.set_yticks(range(len(mi_df)))
    ax.set_yticklabels([f.replace('feat_', '') for f in mi_df['feature']], fontsize=8)
    ax.set_xlabel('Correlation with Target')
    ax.set_title('Volatility Feature Correlation Direction')
    ax.axvline(0, color='gray', linestyle='--')
    ax.invert_yaxis()
    
    # Vol quintile returns
    ax = axes[2]
    if 'vol_quintile' in df.columns:
        q_data = df.groupby('vol_quintile', observed=True)['target_return'].agg(['mean', 'std'])
        ax.bar(range(len(q_data)), q_data['mean'] * 100, 
               yerr=q_data['std'] * 100 / np.sqrt(len(df)//5),
               color='#3498db', alpha=0.7)
        ax.set_xticks(range(len(q_data)))
        ax.set_xticklabels(q_data.index, fontsize=8)
        ax.set_ylabel('Mean Return (%)')
        ax.set_title('Return by Volatility Quintile')
        ax.axhline(0, color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(EDA_DIR / 'volatility_deep_dive.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved volatility_deep_dive.png")


# ================================================================
# TASK 4: FEATURE ENGINEERING v2
# ================================================================
def feature_engineering_v2(df):
    """Build improved feature set based on EDA findings."""
    print("\n" + "="*70)
    print("TASK 4: FEATURE ENGINEERING v2")
    print("="*70)
    
    import duckdb
    DB_PATH = WORKSPACE / "polymarket-alpha" / "data" / "polymarket_alpha.duckdb"
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    # Load raw perp data for new feature computation
    perp = con.execute("""
        SELECT datetime as ts, open, high, low, close, volume,
               taker_buy_base, taker_buy_ratio
        FROM btc_perp_1m ORDER BY timestamp
    """).fetchdf()
    perp = perp.set_index('ts').sort_index()
    
    # Load funding
    funding = con.execute("""
        SELECT EPOCH_MS(timestamp) as ts, funding_rate
        FROM btc_funding_rate ORDER BY timestamp
    """).fetchdf()
    
    con.close()
    
    returns = perp['close'].pct_change()
    
    print("\n  Building v2 features...")
    v2 = pd.DataFrame(index=perp.index)
    
    # ─── A. MEAN-REVERSION FEATURES (NEW EMPHASIS) ───
    
    # Multi-timeframe RSI
    for window in [5, 14, 28, 56]:
        delta = perp['close'].diff()
        gain = delta.clip(lower=0).rolling(window, min_periods=1).mean()
        loss = (-delta).clip(lower=0).rolling(window, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        v2[f'rsi_{window}'] = 100 - (100 / (1 + rs))
    
    # RSI deviation from 50 (mean-reversion distance)
    v2['rsi_14_dev'] = v2['rsi_14'] - 50
    v2['rsi_14_dev_sq'] = v2['rsi_14_dev'] ** 2  # quadratic for threshold effects
    
    # Bollinger %B (position within bands)
    for window in [20, 60]:
        ma = perp['close'].rolling(window, min_periods=1).mean()
        std = perp['close'].rolling(window, min_periods=1).std()
        v2[f'bb_pctb_{window}'] = (perp['close'] - (ma - 2*std)) / (4 * std.replace(0, np.nan))
    
    # Keltner Channel position
    for window in [20]:
        ema = perp['close'].ewm(span=window).mean()
        atr = (perp['high'] - perp['low']).rolling(window, min_periods=1).mean()
        v2[f'keltner_pos_{window}'] = (perp['close'] - ema) / (1.5 * atr.replace(0, np.nan))
    
    # Return autocorrelation (negative = mean-reverting regime)
    for window in [30, 60, 240]:
        v2[f'return_autocorr_{window}'] = returns.rolling(window, min_periods=10).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 10 else 0, raw=False
        )
    
    # Z-scored returns (how extreme is current move)
    for window in [15, 60, 240]:
        ret_ma = returns.rolling(window, min_periods=1).mean()
        ret_std = returns.rolling(window, min_periods=1).std()
        v2[f'return_zscore_{window}'] = (returns - ret_ma) / ret_std.replace(0, np.nan)
    
    # ─── B. VOLATILITY STRUCTURE FEATURES (KEPT — PROVEN EDGE) ───
    
    # HAR-RV at optimal horizons
    for window in [5, 15, 60, 240]:
        label = {5:'5m', 15:'15m', 60:'1h', 240:'4h'}[window]
        v2[f'rv_{label}'] = returns.rolling(window, min_periods=max(1,window//2)).std() * np.sqrt(window)
    
    # RV ratios (regime detection)
    v2['rv_ratio_5m_1h'] = v2['rv_5m'] / v2['rv_1h'].replace(0, np.nan)
    v2['rv_ratio_15m_4h'] = v2['rv_15m'] / v2['rv_4h'].replace(0, np.nan)
    
    # Garman-Klass
    log_hl = np.log(perp['high'] / perp['low'].replace(0, np.nan)) ** 2
    log_co = np.log(perp['close'] / perp['open'].replace(0, np.nan)) ** 2
    for window in [15, 60]:
        label = {15:'15m', 60:'1h'}[window]
        v2[f'gk_vol_{label}'] = np.sqrt(
            0.5 * log_hl.rolling(window, min_periods=window//2).mean() -
            (2*np.log(2)-1) * log_co.rolling(window, min_periods=window//2).mean()
        )
    
    # Yang-Zhang
    log_oc = np.log(perp['open'] / perp['close'].shift(1).replace(0, np.nan))
    log_co_yz = np.log(perp['close'] / perp['open'].replace(0, np.nan))
    log_ho = np.log(perp['high'] / perp['open'].replace(0, np.nan))
    log_lo = np.log(perp['low'] / perp['open'].replace(0, np.nan))
    
    for window in [60, 240]:
        label = {60:'1h', 240:'4h'}[window]
        k = 0.34 / (1.34 + (window+1)/(window-1))
        ov = log_oc.rolling(window, min_periods=window//2).var()
        ocv = log_co_yz.rolling(window, min_periods=window//2).var()
        rsv = (log_ho*(log_ho-log_co_yz) + log_lo*(log_lo-log_co_yz)).rolling(window, min_periods=window//2).mean()
        v2[f'yz_vol_{label}'] = np.sqrt(ov + k*ocv + (1-k)*rsv)
    
    # Vol of vol
    v2['vol_of_vol'] = v2['rv_15m'].rolling(60, min_periods=15).std()
    
    # Vol percentile (regime indicator)
    v2['rv_1h_pctile'] = v2['rv_1h'].rolling(1440, min_periods=60).rank(pct=True)
    
    # GARCH conditional variance
    try:
        from arch import arch_model
        returns_4h = returns.resample('4h').sum().dropna()
        if len(returns_4h) > 100:
            garch = arch_model(returns_4h * 100, vol='Garch', p=1, q=1, dist='t', rescale=False)
            garch_fit = garch.fit(disp='off', show_warning=False)
            v2['garch_cond_vol'] = garch_fit.conditional_volatility.reindex(v2.index, method='ffill')
            v2['garch_std_resid'] = (garch_fit.resid / garch_fit.conditional_volatility.replace(0, np.nan)).reindex(v2.index, method='ffill')
    except:
        v2['garch_cond_vol'] = np.nan
        v2['garch_std_resid'] = np.nan
    
    # ─── C. SEASONALITY FEATURES (NEW) ───
    
    v2['hour_sin'] = np.sin(2 * np.pi * v2.index.hour / 24)
    v2['hour_cos'] = np.cos(2 * np.pi * v2.index.hour / 24)
    v2['dow_sin'] = np.sin(2 * np.pi * v2.index.dayofweek / 7)
    v2['dow_cos'] = np.cos(2 * np.pi * v2.index.dayofweek / 7)
    
    # ─── D. KEPT ORDER FLOW (TOP 3 ONLY) ───
    v2['taker_buy_ratio_15m'] = perp['taker_buy_ratio'].rolling(15, min_periods=1).mean()
    v2['taker_imbalance_15m'] = ((perp['taker_buy_base'] - (perp['volume'] - perp['taker_buy_base'])) / 
                                  perp['volume'].replace(0, np.nan)).rolling(15, min_periods=1).mean()
    
    # Funding rate z-score
    funding_s = funding.set_index('ts').sort_index()
    funding_s = funding_s[~funding_s.index.duplicated(keep='first')]
    v2['funding_rate'] = funding_s['funding_rate'].reindex(v2.index, method='ffill')
    fr = funding_s['funding_rate'].dropna()
    fr_z = (fr - fr.rolling(30, min_periods=5).mean()) / fr.rolling(30, min_periods=5).std().replace(0, np.nan)
    v2['funding_rate_zscore'] = fr_z.reindex(v2.index, method='ffill')
    
    # ─── E. RETURNS (KEPT) ───
    v2['return_1m'] = returns
    v2['return_5m'] = perp['close'].pct_change(5)
    v2['return_15m'] = perp['close'].pct_change(15)
    v2['return_1h'] = perp['close'].pct_change(60)
    
    # ─── F. PRICE LEVEL ───
    v2['hl_range_15m'] = ((perp['high']-perp['low'])/perp['close'].replace(0,np.nan)).rolling(15,min_periods=1).mean()
    
    n_features = len([c for c in v2.columns])
    print(f"  v2 feature set: {n_features} features")
    print(f"  Categories:")
    
    cats = {
        'Mean-Reversion': [c for c in v2.columns if 'rsi' in c or 'bb_' in c or 'keltner' in c or 'autocorr' in c or 'zscore' in c],  
        'Volatility': [c for c in v2.columns if 'rv_' in c or 'gk_' in c or 'yz_' in c or 'garch' in c or 'vol_of' in c],
        'Seasonality': [c for c in v2.columns if 'hour_' in c or 'dow_' in c],
        'Order Flow (top 3)': [c for c in v2.columns if 'taker_' in c or 'funding' in c],
        'Returns/Price': [c for c in v2.columns if 'return_' in c or 'hl_' in c],
    }
    for cat, feats in cats.items():
        print(f"    {cat}: {len(feats)} features ({', '.join(feats[:4])}...)")
    
    return v2, cats


def evaluate_v2_features(v2_df, markets_df, cats):
    """Evaluate v2 features with ablation study."""
    print("\n  ═══ v2 EVALUATION ═══")
    
    # Align to markets
    markets = markets_df.sort_values('close_time').copy()
    markets['close_dt'] = pd.to_datetime(markets['close_time'], utc=True)
    
    btc_markets = markets[markets['close_time'].notna()].copy()
    
    v2_utc = v2_df.copy()
    if v2_utc.index.tz is None:
        v2_utc.index = v2_utc.index.tz_localize('UTC')
    
    results = []
    for _, market in btc_markets.iterrows():
        close_time = market['close_dt']
        feature_time = close_time - pd.Timedelta(minutes=15)
        
        try:
            idx = v2_utc.index.get_indexer([feature_time], method='nearest')[0]
            close_idx = v2_utc.index.get_indexer([close_time], method='nearest')[0]
            if idx < 0 or close_idx < 0 or idx >= len(v2_utc) or close_idx >= len(v2_utc):
                continue
            
            price_start = v2_utc.iloc[idx].get('return_1m', np.nan)
            # Recompute direction from actual close prices
            # Use close column from v2 context
            row = v2_utc.iloc[idx]
            close_row = v2_utc.iloc[close_idx]
            
            result = {'close_time': close_time, 'target_direction': market['target_direction']}
            for col in v2_utc.columns:
                result[f'feat_{col}'] = row[col]
            results.append(result)
        except:
            continue
    
    if not results:
        # Fall back to using existing market_targets data
        print("  Using existing market_targets for v2 evaluation...")
        orig = pd.read_parquet(FEATURES_DIR / "market_targets.parquet")
        
        # Resample v2 to 5min
        v2_5m = v2_df.resample('5min').last().dropna(how='all')
        v2_utc = v2_5m.copy()
        if v2_utc.index.tz is None:
            v2_utc.index = v2_utc.index.tz_localize('UTC')
        
        results = []
        for _, market in orig.iterrows():
            ft = pd.Timestamp(market['feature_time'])
            if ft.tz is None:
                ft = ft.tz_localize('UTC')
            try:
                idx = v2_utc.index.get_indexer([ft], method='nearest')[0]
                if idx < 0 or idx >= len(v2_utc):
                    continue
                time_diff = abs((v2_utc.index[idx] - ft).total_seconds())
                if time_diff > 600:
                    continue
                row = v2_utc.iloc[idx]
                result = {'target_direction': market['target_direction'], 'target_return': market['target_return']}
                for col in v2_utc.columns:
                    result[f'feat_{col}'] = row[col]
                results.append(result)
            except:
                continue
    
    v2_market = pd.DataFrame(results)
    print(f"  Aligned {len(v2_market):,} samples for v2 evaluation")
    
    if len(v2_market) < 100:
        print("  ⚠️ Insufficient aligned samples, skipping evaluation")
        return {}
    
    # Evaluate
    feat_cols = [c for c in v2_market.columns if c.startswith('feat_')]
    X = v2_market[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = v2_market['target_direction']
    
    scaler = StandardScaler()
    tscv = TimeSeriesSplit(n_splits=5)
    
    eval_results = {}
    
    # ZeroR
    zeror = max(y.mean(), 1 - y.mean())
    eval_results['ZeroR'] = {'accuracy': zeror, 'auc': 0.5}
    
    # Feature category ablation
    feature_groups = {
        'ALL v2': feat_cols,
        'Mean-Reversion only': [f'feat_{c}' for c in cats.get('Mean-Reversion', []) if f'feat_{c}' in feat_cols],
        'Volatility only': [f'feat_{c}' for c in cats.get('Volatility', []) if f'feat_{c}' in feat_cols],
        'MR + Volatility': [f'feat_{c}' for c in cats.get('Mean-Reversion', []) + cats.get('Volatility', []) if f'feat_{c}' in feat_cols],
        'MR + Vol + Season': [f'feat_{c}' for c in cats.get('Mean-Reversion', []) + cats.get('Volatility', []) + cats.get('Seasonality', []) if f'feat_{c}' in feat_cols],
    }
    
    for name, feats in feature_groups.items():
        if not feats:
            continue
        accs, aucs = [], []
        for train_idx, test_idx in tscv.split(X):
            X_tr = scaler.fit_transform(X.iloc[train_idx][feats])
            X_te = scaler.transform(X.iloc[test_idx][feats])
            model = LogisticRegression(max_iter=500, C=0.1)
            model.fit(X_tr, y.iloc[train_idx])
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1]
            accs.append(accuracy_score(y.iloc[test_idx], y_pred))
            try:
                aucs.append(roc_auc_score(y.iloc[test_idx], y_prob))
            except:
                aucs.append(0.5)
        eval_results[name] = {
            'accuracy': np.mean(accs), 'accuracy_std': np.std(accs),
            'auc': np.mean(aucs), 'auc_std': np.std(aucs),
            'n_features': len(feats),
        }
    
    print(f"\n  {'Model':<30} {'Accuracy':>12} {'AUC':>12} {'N':>5}")
    print(f"  {'-'*62}")
    for name, r in sorted(eval_results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        acc = r['accuracy']
        auc = r['auc']
        n = r.get('n_features', '-')
        std = r.get('accuracy_std', 0)
        marker = '★' if acc > zeror + 0.005 else ' '
        print(f"  {marker}{name:<29} {acc:.4f}±{std:.3f} {auc:.4f} {n:>5}")
    
    # Save v2 features
    v2_market.to_parquet(FEATURES_DIR / "market_targets_v2.parquet", index=False)
    print(f"\n  Saved market_targets_v2.parquet ({len(v2_market):,} rows)")
    
    return eval_results


def main():
    print("="*70)
    print("PHASE 2.5: THESIS PIVOT & EDGE VALIDATION")
    print(f"Time: {datetime.now().isoformat()}")
    print("="*70)
    
    # Load existing market-aligned data
    df = pd.read_parquet(FEATURES_DIR / "market_targets.parquet")
    print(f"Loaded {len(df):,} samples")
    
    # Task 1: Profitability
    profitability_analysis(df)
    
    # Task 2: Mean-reversion
    mean_reversion_analysis(df)
    
    # Task 3: Volatility
    volatility_analysis(df)
    
    # Task 4: Feature Engineering v2
    v2_df, cats = feature_engineering_v2(df)
    eval_results = evaluate_v2_features(v2_df, df, cats)
    
    print(f"\n{'='*70}")
    print("PHASE 2.5 ANALYSIS COMPLETE ✅")
    print(f"{'='*70}")
    
    return eval_results

if __name__ == '__main__':
    results = main()
