"""
collect_all.py — Master Data Collection Orchestrator
=====================================================

Runs all data collection stages in order. Each stage is isolated —
a failure in one does not affect others.

Usage:
    python -m src.data_collection.collect_all [--config config.yaml] [--stage STAGE]

Stages (run in order):
    1. macro      - FOMC/CPI event calendar (static, instant)
    2. cross      - SPY, DXY, GLD, TLT, VIX via Yahoo Finance
    3. onchain    - CoinMetrics BTC network data
    4. deribit    - DVOL index + options chain snapshot
    5. funding    - Binance perpetual funding rates + open interest
    6. binance    - BTC/ETH OHLCV at multiple timeframes
    7. polymarket - Bracket metadata + CLOB/Gamma price history
    8. goldsky    - Process orderFilled → trade prices

FIXES (2026-02-07):
    - Auto-find bracket CSV in multiple locations (project root, data dirs)
    - Auto-copy bracket CSV to expected location
    - Corrected symbol_map inversion for cross_asset
    - Isolated error handling — each stage runs independently
"""

import os
import sys
import time
import logging
import argparse
import shutil
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def find_file(filename: str, search_dirs: list) -> str:
    """
    Search for a file in multiple directories.
    Returns the first path found, or empty string.
    """
    for d in search_dirs:
        candidate = os.path.join(d, filename)
        if os.path.exists(candidate):
            return candidate
    # Also check current directory and parent
    for d in [".", "..", os.path.dirname(os.path.abspath(__file__))]:
        candidate = os.path.join(d, filename)
        if os.path.exists(candidate):
            return candidate
    return ""


def run_stage(stage_name: str, config: dict) -> bool:
    """
    Run a single collection stage.
    Returns True on success, False on failure.
    Each stage is isolated — a failure in one does not affect others.
    """
    start = time.time()
    success = True

    try:
        if stage_name == "binance":
            from .binance_ohlcv import collect_all_binance_data
            results = collect_all_binance_data(config)
            logger.info(f"Binance OHLCV results: {results}")

        elif stage_name == "funding":
            from .binance_funding import collect_all_funding_data
            results = collect_all_funding_data(config)
            logger.info(f"Funding results: {results}")

        elif stage_name == "deribit":
            from .deribit_data import collect_all_deribit_data
            results = collect_all_deribit_data(config)
            logger.info(f"Deribit results: {results}")

        elif stage_name == "cross":
            from .cross_asset_data import collect_all_cross_asset_data
            output_dir = os.path.join(config["paths"]["data_raw"], "cross_asset")
            symbols = config["data_collection"]["cross_asset"]["symbols"]
            # Config format: {name: ticker} → need {ticker: name}
            symbol_map = {v: k for k, v in symbols.items()}
            collect_all_cross_asset_data(
                symbols=symbol_map,
                start_date=config["data_collection"]["cross_asset"]["start_date"],
                output_dir=output_dir,
            )

        elif stage_name == "onchain":
            from .onchain_data import collect_onchain_data
            output_dir = os.path.join(config["paths"]["data_raw"], "onchain")
            collect_onchain_data(
                asset=config["data_collection"]["onchain"]["asset"],
                start_date=config["data_collection"]["onchain"]["start_date"],
                output_dir=output_dir,
                metrics=config["data_collection"]["onchain"]["metrics"],
            )

        elif stage_name == "macro":
            from .macro_events import build_macro_calendar
            output_dir = os.path.join(config["paths"]["data_raw"], "macro")
            build_macro_calendar(output_dir=output_dir)

        elif stage_name == "polymarket":
            from .polymarket_brackets import load_and_parse_brackets
            from .polymarket_prices import collect_bracket_price_histories
            import pandas as pd

            # Search for bracket markets CSV in multiple locations
            search_dirs = [
                os.path.join(config["paths"]["data_raw"], "polymarket"),
                ".",
                config["paths"]["data_raw"],
                os.path.join(config["paths"]["data_raw"], "deribit"),
            ]
            bracket_file = find_file("btc_bracket_markets_2025.csv", search_dirs)

            if not bracket_file:
                logger.error(
                    "btc_bracket_markets_2025.csv not found in any of: "
                    f"{search_dirs}. Place it in data/raw/polymarket/ or project root."
                )
                success = False
            else:
                logger.info(f"Found bracket CSV at: {bracket_file}")

                # Copy to expected location if not already there
                expected_dir = os.path.join(config["paths"]["data_raw"], "polymarket")
                expected_path = os.path.join(expected_dir, "btc_bracket_markets_2025.csv")
                if os.path.abspath(bracket_file) != os.path.abspath(expected_path):
                    os.makedirs(expected_dir, exist_ok=True)
                    shutil.copy2(bracket_file, expected_path)
                    logger.info(f"  Copied to {expected_path}")

                # Parse brackets
                df_brackets = load_and_parse_brackets(bracket_file, config)
                logger.info(f"Loaded {len(df_brackets)} bracket market records")

                # Collect prices (CLOB + Gamma)
                output_dir = os.path.join(config["paths"]["data_raw"], "polymarket")
                results = collect_bracket_price_histories(df_brackets, output_dir)
                logger.info(f"Polymarket results: {results}")

        elif stage_name == "goldsky":
            from .goldsky_trades import process_goldsky_trades

            # Goldsky requires a pre-downloaded orderFilled.csv
            search_dirs = [
                os.path.join(config["paths"]["data_raw"], "goldsky"),
                ".",
                config["paths"]["data_raw"],
            ]
            goldsky_file = find_file("orderFilled.csv", search_dirs)

            if not goldsky_file:
                logger.warning(
                    "orderFilled.csv not found — skipping Goldsky stage. "
                    "Download from Goldsky or warproxxx/poly_data snapshot."
                )
                success = False
            else:
                output_dir = os.path.join(config["paths"]["data_raw"], "goldsky")
                process_goldsky_trades(goldsky_file, output_dir, config)

        else:
            logger.error(f"Unknown stage: {stage_name}")
            success = False

    except Exception as e:
        logger.error(f"Stage {stage_name} failed: {e}", exc_info=True)
        success = False

    elapsed = time.time() - start
    status = "SUCCESS" if success else "FAILED"
    logger.info(f"\n  {stage_name}: {status} ({elapsed:.1f}s)\n")

    return success


def main():
    parser = argparse.ArgumentParser(description="BTC Bracket Arb - Data Collection")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument(
        "--stage",
        choices=["binance", "funding", "deribit", "cross", "onchain",
                 "macro", "polymarket", "goldsky", "all"],
        default="all",
        help="Which collection stage to run",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("data_collection.log"),
        ],
    )

    config = load_config(args.config)

    # Create output directories
    for dir_key in ["data_raw", "data_processed", "data_features"]:
        os.makedirs(config["paths"][dir_key], exist_ok=True)

    # Standard execution order
    stages = ["macro", "cross", "onchain", "deribit", "funding",
              "binance", "polymarket", "goldsky"]

    if args.stage != "all":
        stages = [args.stage]

    results = {}
    for stage in stages:
        results[stage] = run_stage(stage, config)

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("COLLECTION SUMMARY")
    logger.info("=" * 70)
    for stage, ok in results.items():
        status = "✓" if ok else "✗"
        logger.info(f"  {status} {stage}")

    n_success = sum(results.values())
    n_total = len(results)
    logger.info(f"\n  {n_success}/{n_total} stages completed successfully")

    if n_success < n_total:
        failed = [s for s, ok in results.items() if not ok]
        logger.info(f"  Failed stages: {', '.join(failed)}")
        logger.info("  Re-run individual stages with: --stage <name>")


if __name__ == "__main__":
    main()