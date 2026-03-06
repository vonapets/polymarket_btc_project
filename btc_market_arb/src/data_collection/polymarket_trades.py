"""
polymarket_trades.py — Process Goldsky orderFilled Data into Trade Prices
=========================================================================

Converts raw Goldsky orderFilled events into structured trade data with
prices, directions, and market mappings. This is the critical pipeline
for obtaining historical Polymarket trade prices.

orderFilled Event Structure (from Goldsky/Polymarket CTF Exchange):
    Each order fill emits TWO events (one per side of the trade):
    - Event 1: Maker side (the resting limit order)
    - Event 2: Taker side (the aggressive market/marketable limit order)
    
    These share the same transactionHash but have complementary asset IDs.

Price Derivation:
    Polymarket uses USDC (6 decimals) as the quote currency and outcome
    tokens (6 decimals) as the base. The price of a YES token is:
    
        price = usdc_amount / token_amount
    
    Where amounts are in their native units (divide by 1e6 for human-readable).

    In the orderFilled data:
    - One side has makerAssetId = 0 (USDC) and the other has a large token ID
    - The side with assetId = 0 is the USDC side
    - price = usdc_side_amount / token_side_amount

Market Mapping:
    The large integer assetId (token1 or token2) maps to specific markets
    via the markets.csv/btc_bracket_markets_2025.csv file. Each market has
    two tokens: token1 (YES) and token2 (NO).

CTF Exchange Addresses (for reference):
    Legacy:  0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E
    Current: 0xC5d563A36AE78145C45a50134d48A1215220f80a

Reference:
    Based on warproxxx/poly_data processing logic.
    https://github.com/warproxxx/poly_data
"""

import os
import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

# USDC has assetId = 0 in the orderFilled events
USDC_ASSET_ID = "0"

# Amount precision: Polymarket uses 6 decimal places (USDC standard)
AMOUNT_DECIMALS = 6
AMOUNT_DIVISOR = 10 ** AMOUNT_DECIMALS


def load_order_filled(
    filepath: str = "data/raw/polymarket/orderFilled.csv",
    chunk_size: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load raw orderFilled CSV from Goldsky.

    The file can be very large (multi-GB). Supports chunked loading.

    Parameters
    ----------
    filepath : str
        Path to orderFilled.csv.
    chunk_size : int, optional
        If set, read in chunks of this many rows.

    Returns
    -------
    pd.DataFrame
        Raw orderFilled data.
    """
    logger.info(f"Loading orderFilled data from {filepath}...")

    # Detect separator (tab or comma)
    with open(filepath, "r") as f:
        header = f.readline()
        sep = "\t" if "\t" in header else ","

    dtype_spec = {
        "timestamp": "int64",
        "maker": "str",
        "makerAssetId": "str",
        "makerAmountFilled": "str",  # Keep as string to avoid float precision issues
        "taker": "str",
        "takerAssetId": "str",
        "takerAmountFilled": "str",
        "transactionHash": "str",
    }

    if chunk_size:
        chunks = pd.read_csv(filepath, sep=sep, dtype=dtype_spec, chunksize=chunk_size)
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(filepath, sep=sep, dtype=dtype_spec)

    logger.info(f"Loaded {len(df):,} orderFilled events")
    logger.info(f"  Timestamp range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    logger.info(
        f"  Date range: "
        f"{pd.to_datetime(df['timestamp'].min(), unit='s')} to "
        f"{pd.to_datetime(df['timestamp'].max(), unit='s')}"
    )

    return df


def load_markets(
    markets_path: str = "data/raw/polymarket/btc_bracket_markets_2025.csv",
) -> Tuple[dict, dict]:
    """
    Build token_id → market_id mapping from markets CSV.

    Returns
    -------
    token_to_market : dict
        Maps token_id (str) → market condition_id
    token_to_side : dict
        Maps token_id (str) → 'YES' or 'NO' (token1=YES, token2=NO)
    """
    df = pd.read_csv(markets_path)

    token_to_market = {}
    token_to_side = {}

    for _, row in df.iterrows():
        market_id = str(row.get("condition_id", row.get("id", "")))

        # token1 and token2 may be stored as scientific notation floats
        # We need the full integer string
        for token_col, side in [("token1", "YES"), ("token2", "NO")]:
            if token_col in row and pd.notna(row[token_col]):
                token_str = str(row[token_col])
                # Handle scientific notation: 6.58186E+76 → full integer
                try:
                    token_int = int(float(token_str))
                    token_str = str(token_int)
                except (ValueError, OverflowError):
                    pass

                token_to_market[token_str] = market_id
                token_to_side[token_str] = side

    logger.info(f"Built mapping for {len(token_to_market)} tokens across {len(df)} markets")
    return token_to_market, token_to_side


def process_order_fills_to_trades(
    df_orders: pd.DataFrame,
    token_to_market: dict,
    token_to_side: dict,
) -> pd.DataFrame:
    """
    Convert raw orderFilled events into structured trade records.

    Processing logic (per warproxxx/poly_data):
    1. Group events by transactionHash
    2. Within each transaction, identify the USDC side (assetId = 0)
       and the token side (large integer assetId)
    3. Compute price = usdc_amount / token_amount
    4. Map token_id → market_id via markets lookup
    5. Determine trade direction (buy YES, sell YES, etc.)

    Parameters
    ----------
    df_orders : pd.DataFrame
        Raw orderFilled events.
    token_to_market : dict
        Token ID → market ID mapping.
    token_to_side : dict
        Token ID → 'YES'/'NO' mapping.

    Returns
    -------
    pd.DataFrame
        Structured trades with columns:
        timestamp, market_id, token_side, maker, taker,
        price, usdc_amount, token_amount, transaction_hash
    """
    logger.info("Processing orderFilled events into trades...")

    trades = []
    n_unmatched = 0
    n_no_market = 0

    # Group by transaction hash - each tx has paired fill events
    # For efficiency with large files, process in chunks
    grouped = df_orders.groupby("transactionHash")

    for tx_hash, group in tqdm(grouped, desc="Processing transactions"):
        if len(group) < 2:
            continue

        # Find the token (non-USDC) side
        # USDC side: assetId = 0 or assetId is very small
        for _, row in group.iterrows():
            maker_asset = str(row["makerAssetId"]).strip()
            taker_asset = str(row["takerAssetId"]).strip()

            # Determine which side is USDC and which is token
            # The maker's asset is what they're offering
            # If makerAssetId = 0, maker is offering USDC (buying tokens)
            # If takerAssetId = 0, taker is offering USDC (buying tokens)

            if maker_asset == USDC_ASSET_ID or maker_asset == "0":
                # Maker is the USDC side → maker is BUYING tokens
                usdc_amount_raw = row["makerAmountFilled"]
                token_id = taker_asset
                token_amount_raw = row["takerAmountFilled"]
                nonusdc_side = "taker"
                maker_direction = "buy"  # Maker is buying tokens with USDC
            elif taker_asset == USDC_ASSET_ID or taker_asset == "0":
                # Taker is the USDC side → taker is BUYING tokens
                usdc_amount_raw = row["takerAmountFilled"]
                token_id = maker_asset
                token_amount_raw = row["makerAmountFilled"]
                nonusdc_side = "maker"
                maker_direction = "sell"  # Maker is selling tokens for USDC
            else:
                # Neither side is USDC - skip (could be token-token swap)
                n_unmatched += 1
                continue

            # Convert amounts to float (divide by 1e6 for USDC decimals)
            try:
                usdc_amount = float(usdc_amount_raw) / AMOUNT_DIVISOR
                token_amount = float(token_amount_raw) / AMOUNT_DIVISOR
            except (ValueError, TypeError):
                continue

            if token_amount <= 0:
                continue

            # Compute price
            price = usdc_amount / token_amount

            # Sanity check: price should be between 0 and 1 for prediction markets
            if not (0 < price <= 1.05):
                continue

            # Map to market
            market_id = token_to_market.get(token_id)
            token_side_label = token_to_side.get(token_id, "unknown")

            if market_id is None:
                n_no_market += 1
                # Still record the trade (can be matched later)
                market_id = "unknown"

            trades.append({
                "timestamp": int(row["timestamp"]),
                "market_id": market_id,
                "token_id": token_id,
                "token_side": token_side_label,
                "maker": row["maker"],
                "taker": row["taker"],
                "nonusdc_side": nonusdc_side,
                "maker_direction": maker_direction,
                "price": round(price, 6),
                "usdc_amount": round(usdc_amount, 2),
                "token_amount": round(token_amount, 2),
                "transaction_hash": tx_hash,
            })

            # Only process one USDC-side row per transaction
            # (the paired event is the mirror)
            break

    df_trades = pd.DataFrame(trades)

    if len(df_trades) > 0:
        df_trades["datetime"] = pd.to_datetime(df_trades["timestamp"], unit="s", utc=True)
        df_trades = df_trades.sort_values("timestamp").reset_index(drop=True)

    logger.info(
        f"Processed {len(df_trades):,} trades "
        f"({n_unmatched:,} unmatched sides, {n_no_market:,} unmapped markets)"
    )

    return df_trades


def filter_btc_bracket_trades(
    df_trades: pd.DataFrame,
    df_brackets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Filter trades to only those belonging to BTC bracket markets.

    Parameters
    ----------
    df_trades : pd.DataFrame
        All processed trades.
    df_brackets : pd.DataFrame
        Bracket market metadata with condition_id.

    Returns
    -------
    pd.DataFrame
        Only trades from BTC bracket markets, enriched with bracket info.
    """
    bracket_ids = set(df_brackets["condition_id"].astype(str).unique())

    mask = df_trades["market_id"].isin(bracket_ids)
    btc_trades = df_trades[mask].copy()

    # Merge bracket metadata
    bracket_info = df_brackets[
        ["condition_id", "lower_bound", "upper_bound", "resolution_date", "question"]
    ].copy()
    bracket_info["condition_id"] = bracket_info["condition_id"].astype(str)

    btc_trades = btc_trades.merge(
        bracket_info,
        left_on="market_id",
        right_on="condition_id",
        how="left",
    )

    logger.info(
        f"Filtered to {len(btc_trades):,} BTC bracket trades "
        f"from {btc_trades['market_id'].nunique()} unique markets"
    )

    return btc_trades


def compute_bracket_price_timeseries(
    btc_trades: pd.DataFrame,
    freq: str = "1h",
) -> pd.DataFrame:
    """
    Aggregate trade-level data into bracket price time series.

    For each bracket market, compute OHLCV at the specified frequency.
    This gives us historical bracket prices for backtesting.

    Parameters
    ----------
    btc_trades : pd.DataFrame
        Filtered BTC bracket trades.
    freq : str
        Aggregation frequency ('1h', '4h', '1d').

    Returns
    -------
    pd.DataFrame
        Multi-indexed by (market_id, datetime) with OHLCV columns.
    """
    if btc_trades.empty:
        return pd.DataFrame()

    btc_trades = btc_trades.copy()
    btc_trades["datetime"] = pd.to_datetime(btc_trades["datetime"])
    btc_trades = btc_trades.set_index("datetime")

    # Group by market and resample
    results = []
    for market_id, group in btc_trades.groupby("market_id"):
        if len(group) < 2:
            continue

        ohlcv = group["price"].resample(freq).agg(
            open="first", high="max", low="min", close="last", count="count"
        )
        ohlcv["volume_usdc"] = group["usdc_amount"].resample(freq).sum()
        ohlcv["market_id"] = market_id
        ohlcv = ohlcv.dropna(subset=["open"])

        # Forward-fill price between trades (last traded price carries)
        ohlcv["close"] = ohlcv["close"].ffill()

        results.append(ohlcv.reset_index())

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


def run_full_pipeline(
    orders_path: str = "data/raw/polymarket/orderFilled.csv",
    markets_path: str = "data/raw/polymarket/btc_bracket_markets_2025.csv",
    output_dir: str = "data/processed",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the complete orderFilled → trades → bracket prices pipeline.

    Returns
    -------
    all_trades : pd.DataFrame
        All processed trades.
    bracket_prices : pd.DataFrame
        BTC bracket price time series.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Load raw data
    df_orders = load_order_filled(orders_path)
    token_to_market, token_to_side = load_markets(markets_path)

    # Step 2: Process to trades
    all_trades = process_order_fills_to_trades(
        df_orders, token_to_market, token_to_side
    )

    # Save all trades
    trades_path = Path(output_dir) / "polymarket_all_trades.parquet"
    all_trades.to_parquet(trades_path, engine="pyarrow", index=False)
    logger.info(f"Saved {len(all_trades):,} trades to {trades_path}")

    # Step 3: Filter to BTC brackets
    df_brackets = pd.read_csv(markets_path)
    btc_trades = filter_btc_bracket_trades(all_trades, df_brackets)

    # Save BTC bracket trades
    btc_path = Path(output_dir) / "btc_bracket_trades.parquet"
    btc_trades.to_parquet(btc_path, engine="pyarrow", index=False)

    # Step 4: Compute price time series
    bracket_prices = compute_bracket_price_timeseries(btc_trades, freq="1h")
    prices_path = Path(output_dir) / "btc_bracket_prices_1h.parquet"
    if not bracket_prices.empty:
        bracket_prices.to_parquet(prices_path, engine="pyarrow", index=False)
        logger.info(f"Saved bracket price series to {prices_path}")

    return all_trades, bracket_prices


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    run_full_pipeline()
