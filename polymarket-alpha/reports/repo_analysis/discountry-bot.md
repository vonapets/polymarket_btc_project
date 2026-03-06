# Repository Analysis: discountry-bot

## Overview
- **Purpose:** Beginner-friendly Python trading bot for Polymarket with WebSocket, gasless trading, and flash crash strategy
- **Language:** Python (async)
- **License:** MIT

## Architecture
- **Project structure:**
  - `src/bot.py` — TradingBot main interface
  - `src/config.py` — Configuration handling
  - `src/client.py` — API clients (CLOB REST, Relayer)
  - `src/signer.py` — EIP-712 order signing
  - `src/crypto.py` — PBKDF2+Fernet key encryption
  - `src/gamma_client.py` — 15-minute market discovery
  - `src/websocket_client.py` — Real-time WebSocket client with OrderbookSnapshot model
  - `strategies/flash_crash_strategy.py` — Pre-built volatility trading strategy
  - `strategies/orderbook_tui.py` — Real-time orderbook TUI display

## API Patterns
- **CLOB REST:** Order placement (`place_order`), cancellation, open order listing, trade history
- **CLOB WebSocket:** Real-time orderbook updates with `on_book` event handler, auto-reconnect
- **Gamma API:** `get_current_15m_market(coin)`, `get_market_info(coin)`, `get_all_15m_markets()`
- **Authentication:** Private key + optional Builder Program credentials for gasless trading 
- **Gasless mode:** Auto-detected when `POLY_BUILDER_API_KEY/SECRET/PASSPHRASE` are present

## Strategy Logic — Flash Crash Strategy
- **Market:** 15-minute Up/Down markets (BTC, ETH, SOL, XRP)
- **Entry:** When probability drops by ≥0.30 (30 cents) within 10 seconds (configurable)
- **Exit:** Take profit at +$0.10 or stop loss at -$0.05
- **Sizing:** Configurable in USDC (default $5)
- **Data required:** Real-time WebSocket orderbook snapshots

## Code Quality
- **Tests:** 89 unit tests covering all functionality
- **Documentation:** Excellent — clear README, API reference table, strategy guide
- **Error handling:** Good async error handling
- **Security:** PBKDF2 (480K iterations) + Fernet encrypted key storage

## Lessons Learned
- Clean Python async architecture for Polymarket trading
- WebSocket `OrderbookSnapshot` model with `mid_price`, `best_bid`, `best_ask` is well-designed
- Flash crash strategy provides a template for event-driven trading
- Gasless trading via Builder Program is production-ready

## Reusable Components
- **Adapt:** `websocket_client.py` (WebSocket orderbook handling), `gamma_client.py` (15-min market discovery), `signer.py` (EIP-712 signing)
- **Follow:** Async bot architecture, config management, key encryption
- **Avoid:** Flash crash strategy directly (too simplistic for ML system)
