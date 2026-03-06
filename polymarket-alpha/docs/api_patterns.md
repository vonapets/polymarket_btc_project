# API Patterns Documentation

## 1. Polymarket CLOB API

**Base URL:** `https://clob.polymarket.com`  
**WebSocket:** `wss://clob-ws.polymarket.com`

### Authentication
- **Builder Program required** for gasless trading (no gas fees on Polygon)
- Credentials: `API_KEY`, `API_SECRET`, `API_PASSPHRASE`
- Orders signed via **EIP-712** using private key
- Wallet must complete one UI trade first to set up on-chain permissions

### REST Endpoints
```
GET  /markets              — List active markets
GET  /markets/{id}         — Get specific market
GET  /order-book/{token}   — Get order book for token
GET  /prices-history       — Historical prices (limited for resolved)
POST /order                — Place limit order
DEL  /order/{id}           — Cancel order
GET  /orders               — List open orders
GET  /trades               — Get trade history
```

### WebSocket Subscriptions
```json
// Subscribe to orderbook updates
{"type": "subscribe", "channel": "book", "assets_id": "TOKEN_ID"}

// Subscribe to trade feed
{"type": "subscribe", "channel": "trade", "assets_id": "TOKEN_ID"}
```

### Key Parameters
- **Tick size:** $0.01 (1 cent)
- **Taker delay:** 500ms (orders wait 500ms before matching as taker)
- **Rate limits:** 15,000 requests / 10 seconds
- **Order types:** GTC limit orders (no market orders)
- **Token IDs:** Large integers (handle as strings to avoid precision loss)

### Order Placement Flow (from discountry-bot)
```python
# 1. Build order
order = {
    "tokenID": "...",
    "price": 0.65,
    "size": 10.0,
    "side": "BUY",  # or "SELL"
    "feeRateBps": 0,
    "nonce": "...",
    "expiration": "...",
}

# 2. Sign with EIP-712
signature = sign_order(order, private_key)

# 3. Submit via CLOB REST
response = POST /order, body={...order, signature}
```

---

## 2. Polymarket Gamma API

**Base URL:** `https://gamma-api.polymarket.com`

### Market Discovery
```
GET /markets                — List markets (supports filters)
GET /markets?slug=...       — Get market by slug
GET /markets?active=true    — Get active markets
GET /events                 — List events
GET /events/{id}            — Get specific event
```

### Market Metadata Format
```json
{
    "conditionId": "0x...",
    "question": "Will BTC be up in the next 15 minutes?",
    "outcomes": ["Up", "Down"],
    "outcomePrices": ["0.55", "0.45"],
    "volume": "12345.67",
    "liquidity": "5000.00",
    "closed": false,
    "resolved": false,
    "endDate": "2026-03-04T17:00:00Z",
    "market_slug": "btc-updown-15m-...",
    "tokens": [
        {"token_id": "123...", "outcome": "Up"},
        {"token_id": "456...", "outcome": "Down"}
    ]
}
```

### 15-Minute Market Discovery Pattern (from discountry-bot)
```python
# Search for current 15-min market
markets = GET /markets?tag=crypto&active=true&closed=false
btc_15m = [m for m in markets if "btc-updown-15m-" in m["market_slug"]]
# Sort by end_date, take the soonest active one
```

### Key Parameters
- **Rate limits:** 15,000 / 10 seconds
- **Pagination:** offset-based
- **No auth required** for read-only access
- Returns `outcomePrices` as strings (parse to float)
- `neg_risk` flag indicates markets using NegRisk framework

---

## 3. Binance API

### Spot REST API
**Base URL:** `https://api.binance.com`

```
GET /api/v3/klines          — OHLCV candlestick data
GET /api/v3/ticker/price    — Current price
GET /api/v3/depth           — Order book snapshot
```

### Futures REST API
**Base URL:** `https://fapi.binance.com`

```
GET /fapi/v1/fundingRate         — Funding rate history
GET /futures/data/openInterestHist  — Open interest (may be geo-restricted)
GET /futures/data/globalLongShortAccountRatio  — Long/short ratio
GET /futures/data/takerlongshortRatio  — Taker buy/sell volume
```

### WebSocket Streams
**Base URL:** `wss://stream.binance.com:9443/ws`

```
# Individual streams
btcusdt@kline_1m        — 1-minute candles
btcusdt@trade            — Individual trades
btcusdt@depth@100ms      — Order book updates (100ms)
btcusdt@bookTicker       — Best bid/ask updates

# Combined stream
wss://stream.binance.com:9443/stream?streams=btcusdt@trade/btcusdt@depth@100ms
```

### Rate Limit Handling
```python
# Spot: 1200 requests/minute, weight-based
# Futures: 2400 requests/minute
# IP ban response: HTTP 418 → wait 120 seconds
# Rate limit: HTTP 429 → exponential backoff
# Transient errors (502/503/504) → retry with backoff
```

### Data Vision (Historical Bulk)
```
# Monthly OHLCV archives (no rate limits)
https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/
# Format: BTCUSDT-1m-2024-01.zip
```

---

## 4. Goldsky Subgraph API (Polymarket On-Chain Data)

### GraphQL Endpoint
Used by `poly_data` for historical order fill data.

```graphql
query {
  orderFilleds(
    first: 1000,
    orderBy: timestamp,
    orderDirection: asc,
    where: { timestamp_gt: "LAST_TIMESTAMP" }
  ) {
    timestamp
    maker
    makerAssetId
    makerAmountFilled
    taker
    takerAssetId
    takerAmountFilled
    transactionHash
  }
}
```

### Key Notes
- Pagination: cursor-based via `timestamp_gt`
- Deduplication: check by `transactionHash`
- Amount normalization: divide by 10^6
- Asset ID "0" = USDC
- Non-zero asset IDs map to market outcome tokens

---

## 5. CoinMetrics Community API

**Base URL:** `https://community-api.coinmetrics.io/v4`

```
GET /timeseries/asset-metrics?assets=btc&metrics=AdrActCnt,HashRate,...&frequency=1d
```

### Available Metrics
- `AdrActCnt` — Active addresses
- `HashRate` — Network hash rate
- `FlowInExNtv` / `FlowOutExNtv` — Exchange flows
- `CapMVRVCur` — MVRV ratio
- `SplyExNtv` — Supply on exchanges
- `ReferenceRateUSD` — Reference price

---

## 6. Execution Decision Matrix

| Scenario | Use REST | Use WebSocket | Latency Target |
|----------|----------|---------------|-----------------|
| Historical data collection | ✅ | ❌ | N/A |
| Live price monitoring | ❌ | ✅ | <50ms |
| Order placement | ✅ | ❌ | <200ms |
| Order book tracking | ❌ | ✅ | <100ms |
| Market discovery | ✅ | ❌ | <1s |
| Fill notifications | ❌ | ✅ | <100ms |
