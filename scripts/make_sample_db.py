from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS markets (
            ticker TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            open_time TEXT NOT NULL,
            series_ticker TEXT NOT NULL,
            event_ticker TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            trade_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            taker_side TEXT NOT NULL,
            no_price INTEGER NOT NULL,
            yes_price INTEGER NOT NULL,
            count INTEGER NOT NULL,
            created_time TEXT NOT NULL,
            FOREIGN KEY (ticker) REFERENCES markets(ticker)
        )
        """
    )


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "weather_markets_sample.db"

    rng = np.random.default_rng(5716)
    base_day = datetime(2025, 10, 21, tzinfo=timezone.utc)
    series_ticker = "KXHIGHDEN"
    num_days = 2
    markets_per_day = 6
    trades_per_market = 80
    price_scale = 10_000

    with sqlite3.connect(db_path) as conn:
        ensure_schema(conn)

        for day_idx in range(num_days):
            open_time = base_day + timedelta(days=day_idx)
            day_tag = open_time.strftime("%Y%m%d")
            event_ticker = f"EVT-{series_ticker}-{day_tag}"

            for m in range(markets_per_day):
                ticker = f"{series_ticker}-{day_tag}-M{m}"
                title = f"{series_ticker} sample market {m} ({open_time.date().isoformat()})"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO markets (ticker, title, open_time, series_ticker, event_ticker)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (ticker, title, open_time.isoformat().replace("+00:00", "Z"), series_ticker, event_ticker),
                )

                start = open_time + timedelta(hours=12)
                for t in range(trades_per_market):
                    created = start + timedelta(minutes=2 * t)
                    yes_price = float(rng.uniform(0.05, 0.95))
                    no_price = 1.0 - yes_price
                    side = rng.choice(["yes", "no"])
                    count = int(rng.integers(1, 15))

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO trades
                            (trade_id, ticker, taker_side, no_price, yes_price, count, created_time)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid4()),
                            ticker,
                            side,
                            int(no_price * price_scale),
                            int(yes_price * price_scale),
                            count,
                            created.isoformat().replace("+00:00", "Z"),
                        ),
                    )

        conn.commit()

    print(f"Wrote synthetic sample DB: {db_path}")


if __name__ == "__main__":
    main()

