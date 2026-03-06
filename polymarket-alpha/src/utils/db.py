"""DB utility — single connection factory for DuckDB."""
import duckdb
from pathlib import Path

DB_PATH = Path.home() / "Desktop/OPUS 4.6 polymarket /polymarket-alpha/data/polymarket_alpha.duckdb"

def get_connection(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=read_only)
