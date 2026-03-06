# Repository Analysis: polymarket-agents

## Overview
- **Purpose:** Official AI agent framework for autonomous trading on Polymarket
- **Language:** Python 3.9
- **Stars/Activity:** Official Polymarket repo, active community
- **License:** MIT

## Architecture
- **Project structure:** `agents/` (core), `connectors/`, `polymarket/`, `utils/`, `scripts/`, `docs/`, `tests/`
- **Key modules:**
  - `connectors/Gamma.py` — GammaMarketClient for market/event metadata
  - `connectors/Polymarket.py` — Full CLOB interaction (orders, trades, data)
  - `connectors/Chroma.py` — Vector DB for RAG (news/data vectorization)
  - `connectors/Objects.py` — Pydantic data models (Trade, Market, Event)
  - `application/trade.py` — Main trading entry point
- **Data flow:** Gamma API → market discovery → LLM reasoning → trade decision → CLOB execution

## API Patterns
- **Polymarket connection:** CLOB REST API via `Polymarket.py` + Gamma REST API via `Gamma.py`
- **Endpoints:** Market fetching, order placement, trade execution, API key initialization
- **WebSocket vs REST:** REST only (no WebSocket implementation)
- **Authentication:** Private key signing (EIP-712) + API key/secret/passphrase (Builder Program)

## Data Handling
- **Data sources:** Polymarket Gamma API, news APIs, web search
- **Storage:** ChromaDB vector store for RAG
- **Schema:** Pydantic models in `Objects.py`

## Strategy Logic
- **Strategy:** LLM-based reasoning with RAG context → trade decisions
- **Entry/exit:** LLM-determined based on market analysis and news context
- **Position sizing:** Not systematic — LLM-driven
- **Edge:** Information advantage via RAG + LLM reasoning (not quantitative)

## Code Quality
- **Test coverage:** Single test directory, minimal tests
- **Documentation:** Good README, inline docs
- **Error handling:** Basic

## Lessons Learned
- LLM-based agents are exploratory, not production quantitative systems
- The Gamma/CLOB connector patterns are reusable and well-structured
- Vector DB (Chroma) for market context is an interesting approach

## Reusable Components
- **Adapt:** `Gamma.py` market discovery, `Polymarket.py` order execution, `Objects.py` data models
- **Follow:** API key initialization flow, market data fetching patterns
- **Avoid:** LLM-driven trade decisions for systematic strategy
