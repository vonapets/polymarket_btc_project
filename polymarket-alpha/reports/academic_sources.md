# Academic Sources: Research Gap Analysis

## Paper 1: Polymarket Arbitrage (Already Analyzed in Phase 0)
- **Citation:** Saguillo et al., "Unravelling the Probabilistic Forest: Arbitrage in Prediction Markets," arXiv:2508.03474, 2025
- **Methodology:** LLM-based market dependency detection, VWAP-based arbitrage identification, on-chain data analysis
- **Relevance:** ★★★★★ — Defines the competitive landscape. Shows $40M extracted, concentrated in politics. Crypto markets underexploited.
- **Implementable techniques:** Combinatorial arbitrage detection across dependent markets (not our strategy, but important competitor understanding)

## Paper 2: GARCH-LSTM Hybrids for BTC Volatility
- **Citation:** Attanasio & Palmucci, "Hybrid GARCH-DL Models for Bitcoin Volatility," MDPI, 2024
- **Methodology:** GARCH(1,1), EGARCH, GJR-GARCH combined with LSTM, GRU, BiLSTM for realized volatility forecasting
- **Key Finding:** Hybrid models significantly outperform standalone GARCH or standalone deep learning in both in-sample and out-of-sample tests
- **Relevance:** ★★★★★ — Directly applicable. We should use GARCH residuals as features in our LightGBM model.
- **Implementable techniques:**
  - GARCH residuals as features (captures volatility clustering not in raw returns)
  - EGARCH leverage effect parameter as regime indicator
  - GJR-GARCH asymmetric response as feature

## Paper 3: HAR-RV vs GARCH for Crypto Intraday
- **Citation:** Scielo, "HAR vs GARCH for Crypto Volatility," 2024
- **Methodology:** HAR-RV (Heterogeneous Autoregressive Realized Volatility) vs GARCH family on BTC intraday data
- **Key Finding:** HAR-RV outperforms GARCH for intraday data (sub-daily), GARCH better for daily
- **Relevance:** ★★★★★ — Our 15-min prediction is intraday → HAR-RV should be primary volatility model
- **Implementable techniques:**
  - HAR-RV(1,5,22): realized vol decomposed into daily, weekly, monthly components
  - Use 5-min realized vol as base frequency
  - Include separate HAR components as features in ML model

## Paper 4: ML for Binary Option Prediction — The Negative Result
- **Citation:** arXiv 2024, "ML Algorithms for Binary Option Prediction" (EUR/USD)
- **Methodology:** Random Forest, Logistic Regression, Gradient Boosting, KNN, MLP, LSTM on EUR/USD binary options
- **Key Finding:** ⚠️ **No ML model outperformed ZeroR baseline** — binary options lack predictable patterns for pure price-based prediction
- **Relevance:** ★★★★★ — CRITICAL WARNING. Pure price prediction on binary options fails.
- **Our Response:** Our edge is NOT pure price prediction. We use:
  1. Exchange order flow (not available to pure price predictors)
  2. Funding rate / OI features (derivatives market intelligence)
  3. Polymarket orderbook dynamics (lagging vs. leading prices)
  4. Temporal features (time-to-expiry creates non-stationary dynamics)

## Paper 5: Probabilistic Crypto Volatility Forecasting
- **Citation:** arXiv 2025, "Probabilistic Forecasting of Cryptocurrency Volatility"
- **Methodology:** Quantile-based methods + residual simulation on statistical and ML base models
- **Key Finding:** Probabilistic forecasting (full distribution) outperforms point forecasts for risk management
- **Relevance:** ★★★★☆ — Supports our quantile regression approach (LightGBM quantile regression)
- **Implementable techniques:**
  - Quantile crossing prevention in multi-quantile models
  - Residual simulation for uncertainty estimation
  - Conformal prediction intervals for model calibration

## Paper 6: ML-Enhanced Binomial Option Pricing
- **Citation:** arXiv, July 2025, "ML Extension of Binomial Option Pricing with Market Microstructure"
- **Methodology:** Random Forest classifiers augment binomial tree with path-dependent transition probabilities
- **Key Finding:** 88.25% AUC in forecasting one-step SPY price movements including bid-ask spread effects
- **Relevance:** ★★★☆☆ — Different market (equity options) but microstructure-aware pricing is analogous
- **Implementable techniques:**
  - Path-dependent transition probabilities (Polymarket price paths)
  - Bid-ask spread as a feature (spread encodes information)

## Paper 7: RNN vs GARCH for BTC Return Volatility
- **Citation:** Econstor/MDPI, 2024, "RNN vs GARCH for BTC Return Volatility"
- **Methodology:** Recurrent Neural Networks vs GARCH for Bitcoin volatility
- **Key Finding:** RNNs outperform GARCH on average but underperform during extreme events. GARCH better for tail risk.
- **Relevance:** ★★★☆☆ — Informs model selection. Use GARCH for risk/tail estimation, ML for average prediction.
- **Implementable techniques:**
  - Ensemble: ML model for expected prediction + GARCH for risk/sizing constraints
  - Regime-switching: use GARCH regime detection to condition ML model

## Paper 8: LLM Quantile Regression for Prices
- **Citation:** arXiv, June 2025, "Quantile Regression with LLMs for Price Prediction"
- **Methodology:** Mistral-7B with quantile heads fine-tuned for distributional price estimation
- **Key Finding:** Significantly outperforms traditional approaches for both point and distributional estimation
- **Relevance:** ★★☆☆☆ — Interesting future direction but too expensive for real-time 15-min prediction
- **Implementable techniques:** Quantile head architecture (can adapt for LightGBM-based quantile regression)

## Gap Analysis: What's Missing in Literature

| Gap | Our Approach | Risk |
|-----|-------------|------|
| No ML work on Polymarket directional prediction specifically | First mover advantage | May find no edge (per Paper 4) |
| No exchange order flow → prediction market models | Novel feature engineering | Data alignment challenges |
| No HAR-RV applied to prediction market pricing | Adapt from crypto vol literature | Need sufficient intraday data |
| No study of Polymarket 15-min market microstructure | Original research opportunity | Limited historical data (~12 months) |
| No cost-aware backtesting for prediction markets | Must build from scratch | Transaction cost modeling is complex |
