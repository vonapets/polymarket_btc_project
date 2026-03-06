# Repository Analysis: polybot

## Overview
- **Purpose:** Open-source Polymarket trading infrastructure with execution, strategy, analytics, and monitoring
- **Language:** Java 21 (Spring Boot microservices)
- **Last updated:** Active (includes AWARE fund next-product layer)
- **License:** MIT

## Architecture
- **Project structure:** 5 microservices + infrastructure:
  - `executor-service` (port 8080) — Order execution, paper sim, settlement
  - `strategy-service` (port 8081) — Strategy runtime, includes GabagoolDirectionalEngine
  - `analytics-service` (port 8082) — Analytics APIs on ClickHouse data
  - `ingestor-service` (port 8083) — Market/user-trade ingestion pipelines
  - `infrastructure-orchestrator-service` (port 8084) — Lifecycle management
- **Data stack:** ClickHouse (analytics DB) + Redpanda (Kafka event streaming)
- **Monitoring:** Grafana + Prometheus + Alertmanager

## Strategy Logic — Gabagool Complete-Set Arbitrage (KEY FINDING)
- **Core signal:** `complete_set_edge = 1.0 - (bid_up + bid_down)` → trade when edge ≥ 1%
- **Market universe:** BTC/ETH 15-minute and 1-hour Up/Down markets
- **Pricing:** Maker mode — bid at `bestBid + tickSize * improveTicks`, never cross ask
- **Inventory skew:** Linear skew ticks based on UP/DOWN imbalance (max 1 tick skew per 200 shares)
- **Sizing:** Discrete share sizing by asset + time-to-end bucket (BTC15m: 11-20 shares, ETH15m: 8-14)
- **Taker top-ups:** End-of-market (last 60s) and fast top-up (3-120s after lead fill) to complete hedges
- **Bankroll caps:** configurable per-order/total fraction of bankroll
- **Paper/Live modes:** `hft.mode: PAPER` for testing, `LIVE` for real execution

## Code Quality
- Production-grade Java microservices with Spring Boot
- Full Docker Compose deployment
- ClickHouse for analytics, Redpanda for event streaming
- Comprehensive logging and health checks
- `research/` directory with Python scripts for analysis

## Lessons Learned
- **Gabagool strategy is a complete-set arb** — direction-agnostic, buys both UP and DOWN
- **500ms taker delay** is a key Polymarket execution parameter
- **Inventory management is critical** — must balance YES/NO positions to avoid directional exposure
- **Wide spreads (>$0.20)** require different quoting logic (quote near mid)
- **Order staleness:** orders >300s are auto-cancelled
- **Starting capital guidance:** $200 with 5% per-order, 50% total exposure caps

## Reusable Components
- **Adapt:** Execution patterns, WebSocket TOB handling, taker delay optimization
- **Follow:** Paper → Live deployment progression, bankroll fraction caps, staleness detection
- **Avoid:** Complete-set arb strategy directly (well-known, competed)
- **Key insight:** This is what `gabagool22` (the top trader) actually runs. Our directional ML strategy must NOT overlap with this approach.
