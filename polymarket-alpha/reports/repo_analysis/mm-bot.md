# Repository Analysis: mm-bot

## Overview
- **Purpose:** Production-grade Polymarket CLOB market-making bot with inventory management
- **Language:** Python 3.11+
- **Architecture:** Modular with separate concerns (config, REST, WebSocket, inventory, quote engine, risk, execution)

## Architecture
- `src/config.py` — Pydantic settings for all parameters
- `src/polymarket/rest_client.py` — REST API client
- `src/polymarket/websocket_client.py` — WebSocket for real-time orderbook
- `src/polymarket/order_signer.py` — Ethereum signing
- `src/inventory/inventory_manager.py` — Balanced YES/NO exposure control
- `src/market_maker/quote_engine.py` — Quote generation with spread calculation
- `src/execution/order_executor.py` — Order placement, cancellation, batching
- `src/risk/risk_manager.py` — Pre-trade validations
- `src/services/auto_redeem.py` — Automatic position redemption

## Key Technical Details
- **Cancel/replace cycle:** 500ms intervals (matched to Polymarket's 500ms taker delay)
- **Quote refresh:** Configurable (default 1000ms)
- **Inventory management:** Mirrored YES/NO positioning, configurable skew limits (default 30%)
- **Performance metrics:** Prometheus at port 9305
- **Gas optimization:** Batch cancellations, gas price in Gwei
- **Auto-redeem:** Settled positions above threshold automatically redeemed

## Lessons Learned
- 500ms taker delay is a critical execution parameter on Polymarket
- Anti-crossing logic prevents accidental taker orders (preserves maker rebates)
- Inventory skew must be monitored — excessive skew = directional risk exposure
- Quote latency target: <100ms generation, 500-1000ms cancel/replace
- Fill rate benchmark: 60-80% passive (maker) fills

## Reusable Components
- **Adapt:** `websocket_client.py` (L2 orderbook + trade feed), `rest_client.py` (REST patterns), `order_signer.py` (signing), risk management framework
- **Follow:** Prometheus metrics integration, structured JSON logging, Docker deployment, Pydantic config
- **Avoid:** Pure MM strategy (competitive, requires large capital and low latency)
