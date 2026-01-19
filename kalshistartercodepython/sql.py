import sqlite3
from pathlib import Path
from decimal import Decimal

DB_PATH = Path("data/weather_markets.db")

# Ensure the parent directory exists before opening the database.
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS markets (
            ticker TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            open_time TEXT NOT NULL,   -- ISO date string
            series_ticker TEXT NOT NULL,
            event_ticker TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            trade_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            taker_side TEXT NOT NULL,
            no_price INTEGER NOT NULL,      -- store cents (e.g. $0.49 -> 49)
            yes_price INTEGER NOT NULL,
            count INTEGER NOT NULL,
            created_time TEXT NOT NULL,    -- ISO timestamp with Z
            FOREIGN KEY (ticker) REFERENCES markets(ticker)
        )
    """)
    conn.commit()

def insert_market(conn, market, series_ticker):
    conn.execute("""
        INSERT OR IGNORE INTO markets (ticker, title, open_time, series_ticker, event_ticker)
        VALUES (?, ?, ?, ?, ?)
    """, (
        market["ticker"],
        market["title"],
        market["open_time"],
        series_ticker,
        market["event_ticker"]
    ))

def insert_trade(conn, trade):
    conn.execute("""
        INSERT OR IGNORE INTO trades
            (trade_id, ticker, taker_side, no_price, yes_price, count, created_time)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        trade["trade_id"],
        trade["ticker"],
        trade["taker_side"],
        int(Decimal(trade["no_price_dollars"]) * 10000),
        int(Decimal(trade["yes_price_dollars"]) * 10000),
        trade["count"],
        trade["created_time"]
    ))
