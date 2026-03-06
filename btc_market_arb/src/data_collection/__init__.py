"""
Data collection module for BTC Bracket Arbitrage.

Responsible for downloading and ingesting all required datasets from:
- Binance (BTC/ETH OHLCV, funding rates, open interest)
- Deribit (DVOL, options chain snapshots)
- Polymarket (bracket markets, order fills, price history)
- Yahoo Finance (SPY, DXY, GLD, TLT, VIX cross-asset data)
- CoinMetrics (on-chain network metrics)
- FRED (FOMC/CPI macro event calendar)
"""
