"""
Evaluate a trained agent on all markets for a specific calendar day.

Given a checkpoint and target date, the script will:
1. Ensure the requested day's markets exist in the SQLite database (optionally
   fetching them from Kalshi if the date is today/tomorrow).
2. Load the saved agent checkpoint.
3. Roll the agent through every market for that day, recording actions,
   balances, and resulting rewards.
4. Produce a matplotlib plot per market showing the yes-price history, the
   agent's equity curve, and vertical markers for every trade decision.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from dotenv import load_dotenv

import sys

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "kalshistartercodepython"))

import sql
from agents.rl_agent import MarketAction, MarketRLAgent, MARKETS_PER_EPISODE
from clients import Environment, KalshiHttpClient
from cryptography.hazmat.primitives import serialization
from matplotlib import pyplot as plt

from training import MarketDataset, MarketEpisode


DEFAULT_DB_PATH = Path("kalshistartercodepython/data/weather_markets.db")
DEFAULT_SERIES = "KXHIGHDEN"
DEFAULT_OUTPUT = Path("plots")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot agent decisions for a specific day.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a saved checkpoint (.pt).")
    parser.add_argument("--date", required=True, help="Target day in YYYY-MM-DD format (UTC).")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path.")
    parser.add_argument("--series", type=str, default=None, help="Override series ticker (defaults to checkpoint config).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory to store generated plots.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (defaults to checkpoint device).")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Exploration rate during rollout.")
    parser.add_argument(
        "--fetch-if-missing",
        action="store_true",
        help="Fetch markets from Kalshi if the requested date (today/tomorrow) is missing.",
    )
    parser.add_argument("--key-id", type=str, default=None, help="Kalshi API key ID (falls back to env/KALSHI_KEY_ID).")
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to Kalshi private key PEM (defaults to env/KALSHI_KEY_FILE or kalshistartercodepython/key).",
    )
    parser.add_argument(
        "--kalshi-env",
        type=str,
        default=None,
        help="Kalshi environment (demo/prod). Defaults to env/KALSHI_ENV or prod.",
    )
    return parser.parse_args()


def parse_target_date(raw: str) -> date:
    try:
        return datetime.fromisoformat(raw).date()
    except ValueError as exc:
        raise ValueError(f"Unable to parse date '{raw}'. Expected YYYY-MM-DD.") from exc


def load_markets_for_date(
    db_path: Path, series_ticker: str, target_date: date
) -> List[Dict[str, str]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT ticker, title, open_time
            FROM markets
            WHERE series_ticker = ?
            ORDER BY open_time ASC
            """,
            (series_ticker,),
        ).fetchall()

    markets: List[Dict[str, str]] = []
    for row in rows:
        open_time = row["open_time"]
        try:
            open_dt = datetime.fromisoformat(open_time.replace("Z", "+00:00"))
        except ValueError:
            continue
        if open_dt.date() == target_date:
            markets.append(
                {"ticker": row["ticker"], "title": row["title"], "open_time": open_time}
            )
    return markets


def build_kalshi_client(key_id: str, key_file: Path, env: Environment) -> KalshiHttpClient:
    with open(key_file, "rb") as fh:
        private_key = serialization.load_pem_private_key(fh.read(), password=None)
    return KalshiHttpClient(key_id=key_id, private_key=private_key, environment=env)


def fetch_markets_for_date(
    client: KalshiHttpClient, series_ticker: str, target_date: date, db_path: Path
) -> bool:
    print(f"Fetching markets for {series_ticker} on {target_date.isoformat()}...")
    cursor: Optional[str] = None
    all_markets: List[Dict[str, str]] = []

    while True:
        params = {"series_ticker": series_ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        resp = client.get("/trade-api/v2/markets", params)
        all_markets.extend(resp.get("markets", []))
        cursor = resp.get("cursor")
        if not cursor:
            break

    def _match_day(market: Dict[str, str]) -> bool:
        ts = market.get("open_time")
        if not ts:
            return False
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).date() == target_date
        except ValueError:
            return False

    matching_markets = [m for m in all_markets if _match_day(m)]
    if not matching_markets:
        print("No markets returned by API for that day.")
        return False

    with sqlite3.connect(db_path) as conn:
        for market in matching_markets:
            sql.insert_market(conn=conn, market=market, series_ticker=series_ticker)
            trades_resp = client.get_trades(ticker=market["ticker"], limit=1000)
            trades = trades_resp.get("trades", []).copy()
            cursor = trades_resp.get("cursor")
            while cursor:
                trades_resp = client.get_trades(ticker=market["ticker"], limit=1000, cursor=cursor)
                trades.extend(trades_resp.get("trades", []))
                cursor = trades_resp.get("cursor")

            for trade in reversed(trades):
                sql.insert_trade(conn=conn, trade=trade)
        conn.commit()
    print(f"Inserted {len(matching_markets)} markets for {target_date.isoformat()}.")
    return True


def maybe_fetch_missing_day(
    db_path: Path,
    series_ticker: str,
    target_date: date,
    fetch_if_missing: bool,
    key_id: Optional[str],
    key_file: Optional[Path],
    env_name: Optional[str],
) -> None:
    if not fetch_if_missing:
        return

    today = datetime.now(timezone.utc).date()
    if target_date > today + timedelta(days=1):
        return

    load_dotenv()
    key_id = key_id or os.getenv("KALSHI_KEY_ID")
    if not key_id:
        raise ValueError("Kalshi key ID missing (set KALSHI_KEY_ID or pass --key-id).")
    key_file = key_file or Path(os.getenv("KALSHI_KEY_FILE", "kalshistartercodepython/key"))
    env_name = env_name or os.getenv("KALSHI_ENV", "demo")
    env = Environment[env_name.upper()]

    client = build_kalshi_client(key_id=key_id, key_file=key_file, env=env)
    fetch_markets_for_date(client, series_ticker, target_date, db_path)


def load_agent_and_dataset(
    checkpoint_path: Path, db_path: Path, override_series: Optional[str], device: Optional[str]
) -> Tuple[MarketRLAgent, MarketDataset, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device or "cpu")
    config = checkpoint.get("config", {})
    series_ticker = override_series or config.get("series_ticker", DEFAULT_SERIES)
    seq_len = config.get("seq_len", 20)
    cash = config.get("cash", 5.0)
    max_trades = config.get("max_trades")

    dataset = MarketDataset(
        db_path=db_path,
        series_ticker=series_ticker,
        seq_len=seq_len,
        cash=cash,
        max_trades=max_trades,
    )

    agent_device = torch.device(device) if device else None
    agent = MarketRLAgent(input_dim=dataset.feature_dim, device=agent_device)
    agent.model.load_state_dict(checkpoint["model_state_dict"])
    agent.policy_head.load_state_dict(checkpoint["policy_head_state_dict"])
    agent.model.eval()
    agent.policy_head.eval()

    return agent, dataset, config


def clone_episode(base: MarketEpisode) -> MarketEpisode:
    features = [feat.detach().clone() for feat in base.features]
    timestamps_raw = getattr(base, "timestamps", [[] for _ in range(len(features))])
    timestamps: List[List[str]] = []
    for idx, ts in enumerate(timestamps_raw):
        if ts and len(ts) != features[idx].size(0):
            timestamps.append(ts[-features[idx].size(0) :])
        else:
            timestamps.append(list(ts))
    cloned = MarketEpisode(
        day=base.day,
        tickers=list(base.market_tickers),
        features=features,
        timestamps=timestamps,
        seq_len=base.seq_len,
        cash=getattr(base, "initial_cash", base.cash),
    )
    if hasattr(base, "market_titles"):
        cloned.market_titles = list(base.market_titles)  # type: ignore[attr-defined]
    return cloned


@dataclass
class EpisodeDiagnostics:
    day: str
    market_tickers: List[str]
    market_titles: List[str]
    price_minutes: List[List[float]]
    yes_prices: List[List[float]]
    equity_minutes: List[float]
    realized_curve: List[float]
    mtm_curve: List[float]
    action_events: List[Tuple[int, float, MarketAction, float, float]]
    total_reward: float


def rollout_episode(
    agent: MarketRLAgent, base_episode: MarketEpisode, epsilon: float
) -> EpisodeDiagnostics:
    episode = clone_episode(base_episode).to(agent.device, move_features=True)
    state = episode.reset()
    done = False
    price_minutes: List[List[float]] = [[] for _ in range(MARKETS_PER_EPISODE)]
    yes_prices: List[List[float]] = [[] for _ in range(MARKETS_PER_EPISODE)]
    equity_minutes: List[float] = []
    realized_curve: List[float] = []
    mtm_curve: List[float] = []
    action_events: List[Tuple[int, float, MarketAction, float, float]] = []
    cumulative_reward = 0.0
    timestamps = getattr(base_episode, "timestamps", [[] for _ in range(MARKETS_PER_EPISODE)])
    base_ts: List[Optional[datetime]] = []
    for ts in timestamps:
        if ts:
            base_ts.append(_parse_iso_timestamp(ts[0]))
        else:
            base_ts.append(None)

    while not done:
        idx = episode.step_idx + episode.seq_len - 1
        current_no_prices: List[float] = []
        current_yes_prices: List[float] = []
        minutes_per_market: List[float] = []
        for market_idx, feat in enumerate(episode.features):
            feature_row = feat[idx]
            no_price = float(feature_row[1].item())
            yes_price = float(feature_row[2].item())
            current_no_prices.append(no_price)
            current_yes_prices.append(yes_price)
            ts_list = timestamps[market_idx] if market_idx < len(timestamps) else []
            base = base_ts[market_idx] if market_idx < len(base_ts) else None
            if ts_list and base and idx < len(ts_list):
                curr_ts = _parse_iso_timestamp(ts_list[idx])
                minutes = (curr_ts - base).total_seconds() / 60.0
            else:
                minutes = float(len(price_minutes[market_idx]))
            minutes_per_market.append(minutes)
            price_minutes[market_idx].append(minutes)
            yes_prices[market_idx].append(yes_price)

        prev_yes = episode.inventory_yes.copy()
        prev_no = episode.inventory_no.copy()

        action = agent.select_action(state, epsilon=epsilon)
        next_state, reward, done = episode.step(action)

        cumulative_reward += float(reward)
        equity_minutes.append(max(minutes_per_market) if minutes_per_market else float(len(equity_minutes)))
        realized_curve.append(cumulative_reward)
        mtm_curve.append(episode._portfolio_value(current_no_prices, current_yes_prices))

        market_idx, action_name = action.to_components()
        if market_idx is not None and 0 <= market_idx < len(minutes_per_market):
            inventory_changed = (
                abs(episode.inventory_yes[market_idx] - prev_yes[market_idx]) > 1e-9
                or abs(episode.inventory_no[market_idx] - prev_no[market_idx]) > 1e-9
            )
        else:
            inventory_changed = False
        if (
            inventory_changed
            and market_idx is not None
            and action_name is not None
            and market_idx < len(minutes_per_market)
        ):
            action_events.append(
                (
                    market_idx,
                    minutes_per_market[market_idx],
                    action,
                    current_yes_prices[market_idx],
                    cumulative_reward,
                )
            )

        if next_state is not None:
            state = next_state

    return EpisodeDiagnostics(
        day=episode.day,
        market_tickers=list(episode.market_tickers),
        market_titles=list(getattr(base_episode, "market_titles", episode.market_tickers)),
        price_minutes=price_minutes,
        yes_prices=yes_prices,
        equity_minutes=equity_minutes,
        realized_curve=realized_curve,
        mtm_curve=mtm_curve,
        action_events=action_events,
        total_reward=cumulative_reward,
    )


ACTION_COLORS: Dict[str, str] = {
    "buy_yes": "#2ca02c",
    "sell_yes": "#d62728",
    "buy_no": "#1f77b4",
    "sell_no": "#ff7f0e",
}


def _parse_iso_timestamp(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts.replace("Z", "+00:00")
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def plot_episode(diag: EpisodeDiagnostics, output_dir: Path, target_date: date) -> Path:
    if not diag.price_minutes or all(len(series) == 0 for series in diag.price_minutes):
        raise ValueError("Episode diagnostics contained no timeline data.")

    fig = plt.figure(figsize=(12, 12))
    grid = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 1.0, 0.6])
    price_axes = []
    for idx in range(len(diag.market_tickers)):
        row = idx // 2
        col = idx % 2
        ax = fig.add_subplot(grid[row, col])
        price_axes.append(ax)
        minutes = diag.price_minutes[idx]
        prices = diag.yes_prices[idx]
        if minutes and prices:
            ax.step(minutes, prices, where="post", color="#1f77b4", label="Yes price ($)")
        ax.set_ylabel("Yes price ($)")
        title = diag.market_titles[idx] if idx < len(diag.market_titles) else diag.market_tickers[idx]
        ax.set_title(f"{title} ({diag.market_tickers[idx]})")
        if row == 2:
            ax.set_xlabel("Minutes since market open")

    ax_equity = fig.add_subplot(grid[3, :])
    if diag.equity_minutes:
        ax_equity.step(
            diag.equity_minutes,
            diag.realized_curve,
            where="post",
            color="#ff7f0e",
            label="Realized PnL ($)",
        )
        ax_equity.step(
            diag.equity_minutes,
            diag.mtm_curve,
            where="post",
            color="#2ca02c",
            linestyle="--",
            label="Mark-to-market ($)",
        )
    ax_equity.set_xlabel("Minutes since market open")
    ax_equity.set_ylabel("Portfolio value ($)")
    ax_equity.legend(loc="upper left")

    for market_idx, minutes, action, price, equity in diag.action_events:
        if market_idx >= len(price_axes):
            continue
        ax = price_axes[market_idx]
        _, action_name = action.to_components()
        color = ACTION_COLORS.get(action_name or "", "#444444")
        ax.axvline(minutes, color=color, linestyle="--", alpha=0.5)
        ax.text(
            minutes,
            price,
            (action_name or "wait").upper(),
            rotation=90,
            color=color,
            fontsize=7,
            va="bottom",
        )

    fig.suptitle(f"{target_date.isoformat()} — {', '.join(diag.market_tickers)}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{target_date.isoformat()}_{diag.day}.png"
    out_path = output_dir / filename
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    target_date = parse_target_date(args.date)

    checkpoint_path = args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    db_path = args.db_path
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    agent, dataset, config = load_agent_and_dataset(
        checkpoint_path=checkpoint_path,
        db_path=db_path,
        override_series=args.series,
        device=args.device,
    )
    series_ticker = config.get("series_ticker", DEFAULT_SERIES)

    markets = load_markets_for_date(db_path, series_ticker, target_date)
    if not markets:
        maybe_fetch_missing_day(
            db_path=db_path,
            series_ticker=series_ticker,
            target_date=target_date,
            fetch_if_missing=args.fetch_if_missing,
            key_id=args.key_id,
            key_file=args.key_file,
            env_name=args.kalshi_env,
        )
        markets = load_markets_for_date(db_path, series_ticker, target_date)

    if not markets:
        print(f"No markets found for {target_date.isoformat()}.")
        return

    day_key = target_date.isoformat()
    day_to_episode = {episode.day: episode for episode in dataset.episodes}
    episode = day_to_episode.get(day_key)
    if episode is None:
        print(f"No aggregated episode available for {day_key}.")
        return

    diag = rollout_episode(agent, episode, epsilon=args.epsilon)
    out_path = plot_episode(diag, output_dir=args.output_dir, target_date=target_date)
    print(
        f"{day_key}: reward={diag.total_reward:.2f}, actions={len(diag.action_events)}, plot={out_path}"
    )


if __name__ == "__main__":
    main()
