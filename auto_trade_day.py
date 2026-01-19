"""
Automated day-trading helper for WeatherGamble.

Given a checkpoint and target date, the script:
1. Ensures that day's markets exist in SQLite (optionally fetching them).
2. Scores every currently-open market with the trained RL agent.
3. Picks the market with the highest expected reward.
4. If account balance >= min_balance, optionally submits a buy order (dry-run by default).
"""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from dotenv import load_dotenv

from agents.rl_agent import MarketRLAgent

import sys
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "kalshistartercodepython"))

from clients import Environment, KalshiHttpClient
from evaluate_day import (
    load_agent_and_dataset,
    maybe_fetch_missing_day,
    rollout_episode,
)
from training import MarketDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score and optionally trade the best market for a given day.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pt).")
    parser.add_argument("--date", required=True, help="Target ISO date (YYYY-MM-DD).")
    parser.add_argument("--db-path", type=Path, default=Path("kalshistartercodepython/data/weather_markets.db"))
    parser.add_argument("--series", type=str, default='KXHIGHDEN', help="Override series ticker (defaults to checkpoint config).")
    parser.add_argument("--device", type=str, default=None, help="Torch device override.")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Exploration epsilon during rollout.")
    parser.add_argument("--min-balance", type=float, default=9.0, help="Minimum cash required before placing an order.")
    parser.add_argument("--order-budget", type=float, default=9.0, help="Maximum dollars to allocate to the trade.")
    parser.add_argument("--contracts", type=int, default=None, help="Optional fixed contract count (overrides budget).")
    parser.add_argument("--fetch-if-missing", action="store_true", help="Fetch trades from Kalshi when DB lacks the date.")
    parser.add_argument("--execute", action="store_true", help="Actually submit the order (otherwise dry-run).")
    parser.add_argument("--key-id", type=str, default=None, help="Kalshi API key ID (defaults to env KALSHI_KEY_ID).")
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="PEM key path (defaults to env KALSHI_KEY_FILE or kalshistartercodepython/key).",
    )
    parser.add_argument(
        "--kalshi-env",
        type=str,
        default=None,
        help="Kalshi environment (demo/prod). Defaults to env KALSHI_ENV or prod.",
    )
    return parser.parse_args()


def parse_target_date(raw: str) -> date:
    try:
        return datetime.fromisoformat(raw).date()
    except ValueError as exc:
        raise ValueError(f"Invalid date '{raw}'. Expected YYYY-MM-DD.") from exc


def build_client(args: argparse.Namespace) -> KalshiHttpClient:
    load_dotenv()
    key_id = args.key_id or os.getenv("KALSHI_KEY_ID")
    if not key_id:
        raise ValueError("Kalshi key ID missing (set KALSHI_KEY_ID or pass --key-id).")
    key_file = args.key_file or Path(os.getenv("KALSHI_KEY_FILE", "kalshistartercodepython/key"))
    if not key_file.exists():
        raise FileNotFoundError(f"Kalshi key file not found: {key_file}")
    env_name = args.kalshi_env or os.getenv("KALSHI_ENV", "demo")
    try:
        env = Environment[env_name.upper()]
    except KeyError as exc:
        raise ValueError(f"Unknown Kalshi environment '{env_name}'. Use demo/prod.") from exc

    from cryptography.hazmat.primitives import serialization

    with open(key_file, "rb") as fh:
        private_key = serialization.load_pem_private_key(fh.read(), password=None)

    return KalshiHttpClient(key_id=key_id, private_key=private_key, environment=env)


def fetch_markets_for_day(client: KalshiHttpClient, series: str, target_date: date) -> List[Dict]:
    cursor: Optional[str] = None
    markets: List[Dict] = []
    while True:
        params = {"series_ticker": series, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        resp = client.get("/trade-api/v2/markets", params)
        markets.extend(resp.get("markets", []))
        cursor = resp.get("cursor")
        if not cursor:
            break

    def same_day(m: Dict) -> bool:
        ts = m.get("open_time")
        if not ts:
            return False
        try:
            open_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return False
        return open_dt.date() == target_date

    return [m for m in markets if same_day(m)]


def is_market_open(market: Dict, now: datetime) -> bool:
    status = (market.get("status") or market.get("state") or "").lower()
    if status in {"open", "trading", "active"}:
        return True
    close_ts = market.get("close_time")
    if close_ts:
        try:
            close_dt = datetime.fromisoformat(close_ts.replace("Z", "+00:00"))
            if close_dt > now:
                return True
        except ValueError:
            pass
    return False


def latest_yes_price(client: KalshiHttpClient, ticker: str) -> Optional[Decimal]:
    trades = client.get_trades(ticker=ticker, limit=1).get("trades", [])
    if not trades:
        return None
    price_str = trades[0].get("yes_price_dollars")
    if price_str is None:
        return None
    return Decimal(price_str)


def extract_available_cash(balance_resp: Dict) -> float:
    def normalize(value) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, dict):
            if "cents" in value:
                return float(value["cents"]) / 100.0
            if "amount" in value:
                return float(value["amount"])
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return None
        if isinstance(value, (int, float)):
            return float(value)
        return None

    for key in ("withdrawable_cash", "available_cash", "cash", "balance"):
        amount = normalize(balance_resp.get(key))
        if amount is not None:
            return amount
    return 0.0


def choose_best_market(
    agent: MarketRLAgent,
    dataset: MarketDataset,
    tickers: Sequence[str],
    epsilon: float,
) -> Optional[Tuple[str, float]]:
    ticker_to_episode = {ep.ticker: ep for ep in dataset.episodes}
    best: Optional[Tuple[str, float]] = None
    for ticker in tickers:
        episode = ticker_to_episode.get(ticker)
        if episode is None:
            continue
        diag = rollout_episode(agent, episode, epsilon=epsilon)
        reward = diag.total_reward
        print(f"Scored {ticker}: expected_reward={reward:.2f}, actions={len(diag.action_events)}")
        if best is None or reward > best[1]:
            best = (ticker, reward)
    return best


def place_yes_order(
    client: KalshiHttpClient,
    ticker: str,
    contracts: int,
    limit_price_cents: int,
) -> Dict:
    payload = {
        "ticker": ticker,
        "type": "limit",
        "side": "buy",
        "contract_count": contracts,
        "price": limit_price_cents,
        "asset_type": "yes",
        "time_in_force": "gfd",
    }
    return client.post("/trade-api/v2/orders", payload)


def main() -> None:
    args = parse_args()
    target_date = parse_target_date(args.date)
    client = build_client(args)

    agent, dataset, config = load_agent_and_dataset(
        checkpoint_path=args.checkpoint,
        db_path=args.db_path,
        override_series=args.series,
        device=args.device,
    )
    series = config.get("series_ticker") or args.series
    if not series:
        raise ValueError("Checkpoint missing series_ticker in config; pass --series.")

    if args.fetch_if_missing:
        maybe_fetch_missing_day(
            db_path=args.db_path,
            series_ticker=series,
            target_date=target_date,
            fetch_if_missing=True,
            key_id=args.key_id,
            key_file=args.key_file,
            env_name=args.kalshi_env,
        )

    markets = fetch_markets_for_day(client, series, target_date)
    now = datetime.now(timezone.utc)
    open_markets = [m for m in markets if is_market_open(m, now)]
    if not open_markets:
        print(f"No open markets for {target_date.isoformat()}")
        return

    ticker_list = [m["ticker"] for m in open_markets if "ticker" in m]
    best = choose_best_market(agent, dataset, ticker_list, epsilon=args.epsilon)
    if not best:
        print("No matching episodes for the day's open markets; nothing to trade.")
        return

    best_ticker, best_reward = best
    print(f"Top candidate: {best_ticker} (expected reward {best_reward:.2f})")

    balance_resp = client.get_balance()
    available_cash = extract_available_cash(balance_resp)
    print(f"Available cash: ${available_cash:.2f}")
    if available_cash < args.min_balance:
        print(f"Insufficient balance (< ${args.min_balance:.2f}); skipping execution.")
        return

    last_price = latest_yes_price(client, best_ticker)
    if last_price is None or last_price <= 0:
        print("Unable to fetch last trade price; skipping execution.")
        return

    spend_budget = min(args.order_budget, available_cash)
    if args.contracts is not None:
        contract_count = max(1, args.contracts)
    else:
        contract_count = int((Decimal(spend_budget) / last_price).quantize(0, rounding=ROUND_DOWN))
    if contract_count <= 0:
        print("Budget too small for even one contract; skipping execution.")
        return

    limit_price_cents = int((last_price * 100).quantize(0))
    print(
        f"Would buy {contract_count} YES contracts of {best_ticker} "
        f"around ${last_price:.2f} (limit {limit_price_cents} cents)"
    )

    if not args.execute:
        print("Dry-run mode: pass --execute to place the order.")
        return

    try:
        response = place_yes_order(
            client=client,
            ticker=best_ticker,
            contracts=contract_count,
            limit_price_cents=limit_price_cents,
        )
        print("Order submitted:", response)
    except Exception as exc:  # noqa: BLE001
        print(f"Order submission failed: {exc}")


if __name__ == "__main__":
    main()
