# Repository Analysis: kalshi-arb

## Overview
- **Purpose:** Cross-platform arbitrage detection between Polymarket and Kalshi for BTC 1-hour price markets
- **Language:** Python (FastAPI backend) + TypeScript (Next.js 14 frontend)
- **License:** MIT

## Architecture
- **Backend:** FastAPI + Uvicorn. Fetches real-time prices from both platforms.
- **Frontend:** Next.js + Tailwind + shadcn/ui. Real-time dashboard with visual cost bars.
- **Data flow:** Polymarket CLOB + Kalshi API → price normalization → cross-platform comparison → arb detection

## API Patterns
- **Polymarket:** CLOB API for current BTC Up/Down market prices
- **Kalshi:** Kalshi API for corresponding hourly BTC markets
- **Polling:** 1-second refresh rate

## Strategy Logic
- **Signal:** When total cost of opposing positions across platforms < $1.00 (risk-free arb)
- **Mechanics:** Buy "Down" on Polymarket + "Yes" on Kalshi (or UP/NO combination)
- **Strike matching:** Aligns Polymarket strike prices with Kalshi strike prices
- **Edge:** The price difference enabling guaranteed profit when combined cost < $1.00

## Code Quality
- Clean separation of frontend/backend
- Well-documented thesis in `thesis.md`
- Real-time monitoring dashboard

## Lessons Learned
- Cross-platform arbitrage is a valid strategy but requires accounts on both platforms
- Strike price matching between platforms is non-trivial
- 1-second polling may miss opportunities (WebSocket recommended)
- Cross-platform execution risk: non-atomic (fills may fail on one side)

## Reusable Components
- **Adapt:** Price normalization logic, cross-platform market matching
- **Follow:** Thesis documentation approach
- **Avoid:** Cross-platform arb directly (requires Kalshi account, execution risk)
