# Repository Analysis: poly-maker

## Overview
- **Purpose:** Market making bot for Polymarket prediction markets
- **Language:** Python 3.9+
- **Author:** @defiance_cr (warproxxx)
- **License:** MIT
- **Critical Warning:** Author explicitly states: "In today's market, this bot is not profitable and will lose money."

## Architecture
- **Modules:** `poly_data` (core MM logic), `poly_merger` (position merging, Node.js), `poly_stats` (account tracking), `poly_utils` (utilities), `data_updater` (market data collection)
- **Config:** Google Sheets-based (spreadsheet for market selection, hyperparameters, trade logging)
- **Package manager:** UV (uv sync)

## Strategy Logic
- Two-sided market making with configurable spreads
- Google Sheets for dynamic market selection and hyperparameter tuning
- Position merging to reduce locked capital
- WebSocket-based order book monitoring

## Lessons Learned
- **Author says unprofitable** — increased competition on Polymarket eliminated edge for simple MM
- Google Sheets config is interesting for rapid experimentation but not production-grade
- Position merging (poly_merger) is important capital efficiency tool
- Wallet must have one trade via UI before API works (permissions setup)
- Data updater should run on different IP than trading bot

## Reusable Components
- **Adapt:** Position merging concept (poly_merger), market data updater pattern
- **Follow:** Incremental market data updates
- **Avoid:** The market making strategy itself (confirmed unprofitable)
