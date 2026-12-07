"""DuckDB Point-in-Time Database Engine for European Equities.

Mirroring Zen's architecture: fast, survivorship-bias free, point-in-time DuckDB archive
storing daily market sessions, fundamentals, and index series.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pandas as pd


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "zen_europe.duckdb"


def get_db_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Return a connection to the local European Zen DuckDB archive."""
    os.makedirs(DB_PATH.parent, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    if not read_only:
        _initialize_schema(con)
    return con


def _initialize_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create point-in-time tables if they do not exist."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            symbol VARCHAR NOT NULL,
            date DATE NOT NULL,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume BIGINT,
            adjusted_close DOUBLE,
            PRIMARY KEY (symbol, date)
        );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS fundamentals (
            symbol VARCHAR NOT NULL,
            fiscal_year INTEGER,
            period_end DATE NOT NULL,
            filing_date DATE NOT NULL,
            revenue DOUBLE,
            operating_income DOUBLE,
            net_income DOUBLE,
            total_assets DOUBLE,
            total_debt DOUBLE,
            total_equity DOUBLE,
            cash_and_equivalents DOUBLE,
            free_cash_flow DOUBLE,
            eps DOUBLE,
            shares_outstanding DOUBLE,
            PRIMARY KEY (symbol, period_end)
        );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS market_breadth (
            date DATE PRIMARY KEY,
            advancers INTEGER,
            decliners INTEGER,
            unchanged INTEGER,
            volume_spikes INTEGER,
            highs_52w INTEGER,
            lows_52w INTEGER,
            breadth_ratio DOUBLE
        );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            trade_id VARCHAR PRIMARY KEY,
            date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            action VARCHAR NOT NULL,
            quantity INTEGER NOT NULL,
            price DOUBLE NOT NULL,
            commission DOUBLE NOT NULL,
            total_cost DOUBLE NOT NULL,
            reason VARCHAR NOT NULL
        );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS paper_portfolio_nav (
            date DATE PRIMARY KEY,
            nav DOUBLE NOT NULL,
            cash DOUBLE NOT NULL,
            equity_value DOUBLE NOT NULL,
            drawdown DOUBLE NOT NULL,
            benchmark_val DOUBLE NOT NULL
        );
    """)


def get_archive_stats() -> Dict[str, Any]:
    """Retrieve summary statistics of the local European archive."""
    con = get_db_connection(read_only=False)
    try:
        price_stats = con.execute("""
            SELECT 
                COUNT(*) as rows_count,
                COUNT(DISTINCT symbol) as symbol_count,
                MIN(date) as min_date,
                MAX(date) as max_date,
                COUNT(DISTINCT date) as sessions_count
            FROM prices
        """).fetchone()

        fund_count = con.execute("SELECT COUNT(*) FROM fundamentals").fetchone()[0]

        return {
            "price_rows": int(price_stats[0] or 0),
            "symbols_count": int(price_stats[1] or 0),
            "first_date": str(price_stats[2]) if price_stats[2] else None,
            "last_date": str(price_stats[3]) if price_stats[3] else None,
            "sessions": int(price_stats[4] or 0),
            "fundamentals_rows": int(fund_count or 0),
            "db_path": str(DB_PATH),
        }
    finally:
        con.close()


def store_prices_df(df: pd.DataFrame, symbol: str) -> int:
    """Store or upsert price history for a given ticker."""
    if df.empty:
        return 0
    records = []
    # Normalize columns
    df_clean = df.copy()
    if "Date" in df_clean.columns:
        df_clean = df_clean.set_index("Date")
    
    for idx, row in df_clean.iterrows():
        try:
            d = pd.to_datetime(idx).date()
            o = float(row.get("Open", row.get("open", 0.0)))
            h = float(row.get("High", row.get("high", 0.0)))
            l = float(row.get("Low", row.get("low", 0.0)))
            c = float(row.get("Close", row.get("close", 0.0)))
            v = int(row.get("Volume", row.get("volume", 0)))
            adj = float(row.get("Adj Close", row.get("adjusted_close", c)))
            records.append((symbol, d, o, h, l, c, v, adj))
        except Exception:
            continue

    if not records:
        return 0

    temp_df = pd.DataFrame(records, columns=[
        "symbol", "date", "open", "high", "low", "close", "volume", "adjusted_close"
    ])

    con = get_db_connection(read_only=False)
    try:
        con.register("temp_prices", temp_df)
        con.execute("""
            INSERT OR REPLACE INTO prices 
            SELECT * FROM temp_prices
        """)
        return len(records)
    finally:
        con.close()


def get_point_in_time_prices(
    symbols: List[str],
    as_of: Optional[str] = None,
    start_date: Optional[str] = None
) -> pd.DataFrame:
    """Query point-in-time prices ensuring zero future leak."""
    con = get_db_connection(read_only=False)
    try:
        sym_list = "', '".join([s.strip().upper() for s in symbols])
        query = f"SELECT symbol, date, open, high, low, close, volume, adjusted_close FROM prices WHERE symbol IN ('{sym_list}')"
        if as_of:
            query += f" AND date <= '{as_of}'"
        if start_date:
            query += f" AND date >= '{start_date}'"
        query += " ORDER BY date ASC, symbol ASC"
        return con.execute(query).df()
    finally:
        con.close()
