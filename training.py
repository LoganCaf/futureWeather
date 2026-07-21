"""
Training utilities that connect the Kalshi SQLite dataset with the RL agent.

The main entry point is `train_agent`, which pulls historical trade data from
`kalshistartercodepython/data/weather_markets.db`, slices it into fixed-length
sequences, and runs a simple DQN-style loop where each episode covers all six
markets that trade on the same calendar day. Observations concatenate the trade
windows for every market alongside the agent's cash and per-market inventory,
and the expanded action space allows buying or selling yes/no contracts for any
individual market (or waiting).
"""
 # all days have 6 markets
from __future__ import annotations

import random
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from time import perf_counter
from decimal import Decimal, ROUND_CEILING
from math import floor, ceil

import torch
from torch import Tensor
from torch.profiler import (
    ProfilerActivity,
    profile as torch_profile,
    schedule as profiler_schedule,
    tensorboard_trace_handler,
)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None

from agents.rl_agent import (
    MarketAction,
    MarketRLAgent,
    MARKETS_PER_EPISODE,
    Transition,
)

PRICE_SCALE = 10_000  # Stored price precision (e.g., $0.4900 -> 4900)


def _parse_timestamp(timestamp: str) -> datetime:
    """Convert Kalshi's ISO timestamps (which end in 'Z') into aware datetimes."""
    if timestamp.endswith("Z"):
        timestamp = timestamp.replace("Z", "+00:00")
    return datetime.fromisoformat(timestamp).astimezone(timezone.utc)


def _encode_trade_features(trades: Sequence[sqlite3.Row]) -> Tensor:
    """
    Convert raw trades into model-ready tensors.

    Returns:
        feature_tensor: shape (num_trades, 5)
    """
    if not trades:
        raise ValueError("Expected at least one trade to encode features.")

    base_time = _parse_timestamp(trades[0]["created_time"])
    features: List[Tensor] = []

    for trade in trades:
        ts = _parse_timestamp(trade["created_time"])
        side_raw = (trade["taker_side"] or "").lower()
        if side_raw not in {"yes", "no"}:
            side = 0.0
        else:
            side = 1.0 if side_raw == "yes" else -1.0

        no_price = float(trade["no_price"]) / PRICE_SCALE
        yes_price = float(trade["yes_price"]) / PRICE_SCALE
        count = torch.log1p(torch.tensor(trade["count"], dtype=torch.float32))
        minutes_since_start = torch.log1p(torch.tensor((ts - base_time).total_seconds() / 60.0))

        features.append(
            torch.tensor(
                [side, no_price, yes_price, count.item(), minutes_since_start.item()], dtype=torch.float32
            )
        )

    feature_tensor = torch.stack(features)
    return feature_tensor


def _maybe_save_training_plot(
    checkpoint_dir: Path, prefix: str, history: Dict[str, List[Optional[float]]]
) -> None:
    """Persist a PNG tracking training/eval reward trends."""
    if plt is None or not history["epoch"]:
        return

    epochs = history["epoch"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, history["train_avg_step"], label="Train avg (per step)", color="#1f77b4")

    def _plot_optional(values: List[Optional[float]], label: str, color: str) -> None:
        xs: List[int] = []
        ys: List[float] = []
        for ep, val in zip(epochs, values):
            if val is not None:
                xs.append(ep)
                ys.append(val)
        if xs:
            ax.plot(xs, ys, label=label, color=color, marker="o", linestyle="--")

    _plot_optional(history["train_eval_avg"], "Train eval", "#2ca02c")
    _plot_optional(history["val_eval_avg"], "Val eval", "#d62728")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average reward")
    ax.set_title("Training Progress")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    out_path = Path(checkpoint_dir) / f"{prefix}_progress.png"
    fig.savefig(out_path)
    plt.close(fig)


@dataclass
class MarketEpisode:
    """Environment wrapper for one trading day spanning multiple markets."""

    day: str
    tickers: List[str]
    features: List[Tensor]  # Each tensor has shape (num_trades, base_feature_dim)
    timestamps: List[List[str]]
    seq_len: int
    cash: float = 5.0

    def __post_init__(self) -> None:
        if len(self.features) != MARKETS_PER_EPISODE:
            raise ValueError(
                f"Expected {MARKETS_PER_EPISODE} markets per episode, got {len(self.features)}."
            )
        base_dims = {feat.size(-1) for feat in self.features}
        if len(base_dims) != 1:
            raise ValueError("All markets must share the same feature dimension.")
        self.base_feature_dim = base_dims.pop()
        aligned_len = min(feat.size(0) for feat in self.features)
        if aligned_len <= self.seq_len:
            raise ValueError(
                f"Day {self.day} does not have enough aligned trades for seq_len={self.seq_len}"
            )
        # Align feature lengths so each market window is comparable.
        self.features = [feat[-aligned_len:].detach() for feat in self.features]
        if self.timestamps:
            trimmed_ts: List[List[str]] = []
            for ts in self.timestamps:
                trimmed_ts.append(ts[-aligned_len:] if ts else [])
            self.timestamps = trimmed_ts
        self.feature_dim = (
            self.base_feature_dim * MARKETS_PER_EPISODE + 1 + 2 * MARKETS_PER_EPISODE
        )
        self.max_steps = aligned_len - self.seq_len
        self.initial_cash = float(self.cash)
        self.market_tickers = list(self.tickers)
        self.ticker = self.day  # Backwards compatibility for legacy code paths.
        self.device = torch.device("cpu")
        self.reset()

    def reset(self) -> Tensor:
        """Reset the internal pointer and portfolio state."""
        self.step_idx = 0
        self.cash = float(self.initial_cash)
        self.inventory_yes = [0.0 for _ in range(MARKETS_PER_EPISODE)]
        self.inventory_no = [0.0 for _ in range(MARKETS_PER_EPISODE)]
        return self._get_state()

    def to(self, device: torch.device, move_features: bool = False) -> "MarketEpisode":
        """
        Sync episode tensors with a device.

        By default the underlying feature tensor stays on CPU so environment
        bookkeeping (which relies on Python floats) avoids synchronizing with
        the GPU each step. Pass `move_features=True` when you actually need the
        raw trades on a non-CPU device (e.g., for batched evaluation).
        """
        self.device = device
        if move_features:
            self.features = [feat.to(device) for feat in self.features]
        return self

    def _get_state(self) -> Tensor:
        windows = []
        start = self.step_idx
        end = start + self.seq_len
        for feat in self.features:
            windows.append(feat[start:end])
        market_window = torch.cat(windows, dim=-1)
        portfolio = torch.tensor(
            [self.cash] + self.inventory_yes + self.inventory_no,
            dtype=torch.float32,
            device=market_window.device,
        )
        portfolio = portfolio.unsqueeze(0).expand(self.seq_len, -1)
        return torch.cat([market_window, portfolio], dim=-1).detach()

    def _current_prices(self) -> Tuple[List[float], List[float]]:
        idx = self.step_idx + self.seq_len - 1
        price_no = [float(feat[idx][1].item()) for feat in self.features]
        price_yes = [float(feat[idx][2].item()) for feat in self.features]
        return price_no, price_yes

    def _next_prices(self) -> Tuple[List[float], List[float]]:
        idx = self.step_idx + self.seq_len
        price_no = [float(feat[idx][1].item()) for feat in self.features]
        price_yes = [float(feat[idx][2].item()) for feat in self.features]
        return price_no, price_yes

    def _terminal_prices(self) -> Tuple[List[float], List[float]]:
        idx = self.seq_len + self.max_steps - 1
        price_no = [float(feat[idx][1].item()) for feat in self.features]
        price_yes = [float(feat[idx][2].item()) for feat in self.features]
        return price_no, price_yes

    def _portfolio_value(self, price_no: Sequence[float], price_yes: Sequence[float]) -> float:
        total = self.cash
        total += sum(inv * price_yes[i] for i, inv in enumerate(self.inventory_yes))
        total += sum(inv * price_no[i] for i, inv in enumerate(self.inventory_no))
        return total

    def getFee(self, price, count):
        price = Decimal(price)
        count = Decimal(count)
        return float(
            Decimal(Decimal(".07") * count * price * Decimal(Decimal(1) - price)).quantize(
                Decimal("0.01"), rounding=ROUND_CEILING
            )
        )

    def _apply_action(
        self, action: MarketAction, price_no: Sequence[float], price_yes: Sequence[float]
    ) -> float:
        """
        Execute the chosen action at the current price and return the
        post-action portfolio value (still marked at `price`).
        """
        market_idx, action_name = action.to_components()
        if market_idx is None or action_name is None:
            return self._portfolio_value(price_no, price_yes)

        yes_price = price_yes[market_idx]
        no_price = price_no[market_idx]

        if action_name == "buy_yes":
            if self.cash > 0.0 and yes_price > 0.01:
                contracts = floor(self.cash / max(yes_price, 1e-6))
                while contracts > 0 and (contracts * yes_price + self.getFee(yes_price, contracts)) > self.cash:
                    contracts -= 1
                if contracts > 0:
                    self.inventory_yes[market_idx] += contracts
                    self.cash -= contracts * yes_price + self.getFee(yes_price, contracts)
        elif action_name == "sell_yes":
            holdings = self.inventory_yes[market_idx]
            if holdings > 0.0:
                self.cash += holdings * yes_price - self.getFee(yes_price, holdings)
                self.inventory_yes[market_idx] = 0.0
        elif action_name == "buy_no":
            if self.cash > 0.0 and no_price > 0.01:
                contracts = floor(self.cash / max(no_price, 1e-6))
                while contracts > 0 and (contracts * no_price + self.getFee(no_price, contracts)) > self.cash:
                    contracts -= 1
                if contracts > 0:
                    self.inventory_no[market_idx] += contracts
                    self.cash -= contracts * no_price - self.getFee(no_price, contracts)
        elif action_name == "sell_no":
            holdings = self.inventory_no[market_idx]
            if holdings > 0.0:
                self.cash += holdings * no_price - self.getFee(no_price, holdings)
                self.inventory_no[market_idx] = 0.0

        return self._portfolio_value(price_no, price_yes)

    def _liquidate(self, price_no: Sequence[float], price_yes: Sequence[float]) -> float:
        """Liquidate any outstanding inventory at the supplied prices."""
        for idx in range(MARKETS_PER_EPISODE):
            yes_holdings = self.inventory_yes[idx]
            no_holdings = self.inventory_no[idx]
            if yes_holdings > 0.0:
                self.cash += yes_holdings * price_yes[idx] - self.getFee(price_yes[idx], yes_holdings)
                self.inventory_yes[idx] = 0.0
            if no_holdings > 0.0:
                self.cash += no_holdings * price_no[idx] - self.getFee(price_no[idx], no_holdings)
                self.inventory_no[idx] = 0.0
        return self.cash

    def step(self, action: MarketAction) -> Tuple[Optional[Tensor], float, bool]:
        """
        Advance the episode by one trade.

        Returns:
            next_state (Tensor or None): Window for the next decision point.
            reward (float): Change in portfolio value after the price update.
            done (bool): True if the episode finished.
        """
        current_price_no, current_price_yes = self._current_prices()
        post_action_value = self._apply_action(action, current_price_no, current_price_yes)

        is_last_step = (self.step_idx + 1) >= self.max_steps
        if is_last_step:
            final_price_no, final_price_yes = self._terminal_prices()
            final_value = self._liquidate(final_price_no, final_price_yes)
            reward = final_value - post_action_value
            self.step_idx += 1
            return None, reward, True

        next_price_no, next_price_yes = self._next_prices()
        value_at_next = self._portfolio_value(next_price_no, next_price_yes)
        reward = value_at_next - post_action_value
        self.step_idx += 1
        next_state = self._get_state()
        return next_state, reward, False


class MarketDataset:
    """Loads markets from SQLite and exposes them as RL episodes."""

    def __init__(
        self,
        db_path: Path,
        series_ticker: str,
        seq_len: int = 20,
        cash: float = 5.0,
        max_trades: Optional[int] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.series_ticker = series_ticker
        self.seq_len = seq_len
        self.cash = cash
        self.max_trades = max_trades
        self.episodes: List[MarketEpisode] = self._load_episodes()
        if not self.episodes:
            raise ValueError(
                f"No episodes available for series {series_ticker} with seq_len={seq_len}"
            )
        self.feature_dim = self.episodes[0].feature_dim

    def _load_episodes(self) -> List[MarketEpisode]:
        episodes: List[MarketEpisode] = []
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                # """
                # SELECT ticker, title, open_time
                # FROM markets
                # WHERE series_ticker = ?
                # ORDER BY open_time ASC, ticker ASC
                # """,
                """
                SELECT ticker, title, open_time
                FROM markets
                WHERE series_ticker = ?
                ORDER BY
                    open_time ASC,
                    CAST(                -- numeric strike (handles both B and T)
                        CASE
                            WHEN ticker LIKE '%-B%'
                                THEN substr(ticker, instr(ticker, '-B') + 2)
                            WHEN ticker LIKE '%-T%'
                                THEN substr(ticker, instr(ticker, '-T') + 2)
                        END AS REAL
                    );
                """,
                
                (self.series_ticker,),
            )
            markets_by_day: Dict[str, List[sqlite3.Row]] = {}
            for row in cursor.fetchall():
                open_time = row["open_time"]
                try:
                    day_key = _parse_timestamp(open_time).date().isoformat()
                except ValueError:
                    continue
                markets_by_day.setdefault(day_key, []).append(row)

            for day_key, day_markets in markets_by_day.items():
                if len(day_markets) != MARKETS_PER_EPISODE:
                    continue

                market_features: List[Tensor] = []
                market_timestamps: List[List[str]] = []
                tickers: List[str] = []
                titles: List[str] = []
                skip_day = False

                for market in sorted(day_markets, key=lambda r: r["open_time"]):
                    ticker = market["ticker"]
                    trades_cursor = conn.execute(
                        """
                        SELECT taker_side, no_price, yes_price, count, created_time
                        FROM trades
                        WHERE ticker = ?
                        ORDER BY created_time ASC
                        """,
                        (ticker,),
                    )
                    trades = trades_cursor.fetchall()
                    if len(trades) <= self.seq_len:
                        skip_day = True
                        break
                    feature_tensor = _encode_trade_features(trades)
                    timestamps = [trade["created_time"] for trade in trades]
                    if self.max_trades is not None:
                        feature_tensor = feature_tensor[-self.max_trades :]
                        timestamps = timestamps[-feature_tensor.size(0) :]
                        if feature_tensor.size(0) <= self.seq_len:
                            skip_day = True
                            break
                    market_features.append(feature_tensor)
                    market_timestamps.append(timestamps)
                    tickers.append(ticker)
                    titles.append(market["title"])

                if skip_day:
                    continue

                episode = MarketEpisode(
                    day=day_key,
                    tickers=tickers,
                    features=market_features,
                    timestamps=market_timestamps,
                    seq_len=self.seq_len,
                    cash=self.cash,
                )
                episode.market_titles = titles  # type: ignore[attr-defined]
                episodes.append(episode)
        return episodes

    def iter_episodes(self, shuffle: bool = True) -> Iterator[MarketEpisode]:
        order = list(range(len(self.episodes)))
        if shuffle:
            random.shuffle(order)
        for idx in order:
            yield self.episodes[idx]


def train_agent(
    agent: MarketRLAgent,
    train_episodes: Sequence[MarketEpisode],
    seq_len: int = 20,
    cash: float = 5.0,
    max_trades: Optional[int] = None,
    start_epoch: int = 0,
    total_epochs: int = 5,
    batch_size: int = 64,
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.05,
    device: Optional[torch.device] = None,
    dataset: Optional[MarketDataset] = None,
    episodes: Optional[Sequence[MarketEpisode]] = None,
    checkpoint_dir: Optional[Path] = None,
    checkpoint_prefix: str = "market_agent",
    profile_dir: Optional[Path] = None,
    num_envs: int = 1,
    val_episodes: Optional[Sequence[MarketEpisode]] = None,
    eval_every: Optional[int] = None,
) -> MarketRLAgent:
    """
    Train the market RL agent using historical trades stored in SQLite.

    Each episode bundles the six markets that share a calendar day. At every
    decision point the agent receives the concatenated trade windows (features:
    taker side, no/yes prices, trade count, log-minutes since market open) for
    every market along with its current cash and per-market inventory. The action
    space includes buying or selling yes/no contracts for any individual market,
    or waiting.

    Args:
        agent: The `MarketRLAgent` instance to train.
        train_episodes: Sequence of `MarketEpisode` objects for training.
        seq_len: Number of trades per observation window.
        cash: dollars the agent starts with.
        max_trades: Optional cap on number of trades per episode (most recent trades kept).
        start_epoch: The starting epoch number (for resuming).
        total_epochs: Total number of epochs to train for.
        batch_size: Batch size used for replay buffer updates.
        epsilon_start: Initial exploration rate for epsilon-greedy policy.
        epsilon_end: Minimum exploration rate after decay.
        device: Torch device override.
        checkpoint_dir: Optional directory to persist checkpoints each epoch.
        checkpoint_prefix: Filename prefix used for saved checkpoints.
        profile_dir: Optional directory to write PyTorch profiler traces; enables profiling when set.
        num_envs: Number of market episodes to advance in parallel during training.
        val_episodes: Optional validation episodes evaluated periodically.
        eval_every: Interval in epochs for periodic evaluation/checkpointing (disabled when None or <= 0).
    """
    if not train_episodes:
        raise ValueError("No episodes available for training.")

    epsilon = epsilon_start
    epsilon_decay = (
        (epsilon_start - epsilon_end) / max(1, total_epochs - start_epoch - 1)
        if total_epochs > start_epoch
        else 0.0
    )

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    profiler_cm = nullcontext()
    if profile_dir is not None:
        profile_dir = Path(profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        profiler_cm = torch_profile(
            activities=activities,
            schedule=profiler_schedule(wait=1, warmup=1, active=2, repeat=1),
            on_trace_ready=tensorboard_trace_handler(str(profile_dir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )

    with profiler_cm as prof:
        num_envs = max(1, min(num_envs, len(train_episodes)))

        eval_interval = eval_every if eval_every and eval_every > 0 else None
        history: Dict[str, List[Optional[float]]] = {
            "epoch": [],
            "train_avg_step": [],
            "train_eval_avg": [],
            "val_eval_avg": [],
        }

        for epoch in range(start_epoch, total_epochs):
            epoch_start = perf_counter()
            total_reward = 0.0
            total_steps = 0

            order = list(range(len(train_episodes)))
            random.shuffle(order)
            next_episode_idx = 0

            active_episodes: List[MarketEpisode] = []
            active_states: List[Tensor] = []
            def start_episode(slot: Optional[int] = None) -> bool:
                nonlocal next_episode_idx
                if next_episode_idx >= len(order):
                    return False
                episode = train_episodes[order[next_episode_idx]].to(
                    torch.device("cpu"), move_features=True
                )
                next_episode_idx += 1
                state = episode.reset()
                if slot is None:
                    active_episodes.append(episode)
                    active_states.append(state)
                else:
                    active_episodes[slot] = episode
                    active_states[slot] = state
                return True

            for _ in range(num_envs):
                if not start_episode():
                    break

            while active_episodes:
                state_batch = torch.stack(active_states, dim=0)
                action_batch = agent.select_action_batch(state_batch, epsilon=epsilon)

                for slot in reversed(range(len(active_episodes))):
                    episode = active_episodes[slot]
                    action = MarketAction(int(action_batch[slot].item()))
                    next_state, reward, done = episode.step(action)

                    total_reward += reward
                    total_steps += 1
                    stored_next_state = (
                        next_state
                        if next_state is not None
                        else torch.zeros_like(active_states[slot])
                    )

                    transition = Transition(
                        state=active_states[slot].detach(),
                        action=torch.tensor(action.value, dtype=torch.long),
                        reward=float(reward),
                        next_state=stored_next_state.detach(),
                        done=done,
                    )
                    agent.store_transition(transition)

                    if done:
                        if start_episode(slot):
                            continue
                        active_episodes.pop(slot)
                        active_states.pop(slot)
                    else:
                        active_states[slot] = next_state

                agent.update(batch_size=batch_size)

                if prof is not None:
                    if agent.device.type == "cuda":
                        torch.cuda.synchronize(agent.device)
                    prof.step()

            epsilon = max(epsilon_end, epsilon - epsilon_decay)
            avg_reward = total_reward / max(total_steps, 1)
            epoch_duration = perf_counter() - epoch_start
            print(
                f"Epoch {epoch + 1}/{total_epochs}: "
                f"steps={total_steps}, total_reward={total_reward:.2f}, "
                f"avg_reward={avg_reward:.4f}, epsilon={epsilon:.3f}, "
                f"time={epoch_duration:.2f}s"
            )

            train_eval_avg = None
            val_eval_avg = None
            if eval_interval and ((epoch + 1) % eval_interval == 0):
                train_total_eval, train_eval_avg, _ = evaluate_agent(
                    agent, train_episodes, epsilon=0.0
                )
                print(
                    f"  Eval (train): total={train_total_eval:.2f}, avg={train_eval_avg:.4f}"
                )
                if val_episodes:
                    val_total_eval, val_eval_avg, _ = evaluate_agent(
                        agent, val_episodes, epsilon=0.0
                    )
                    print(
                        f"  Eval (val): total={val_total_eval:.2f}, avg={val_eval_avg:.4f}"
                    )

            history["epoch"].append(epoch + 1)
            history["train_avg_step"].append(avg_reward)
            history["train_eval_avg"].append(train_eval_avg)
            history["val_eval_avg"].append(val_eval_avg)

            if checkpoint_dir is not None:
                ckpt_name = f"{checkpoint_prefix}_epoch{epoch + 1}"
                if train_eval_avg is not None:
                    ckpt_name += f"_train{train_eval_avg:+.4f}"
                if val_eval_avg is not None:
                    ckpt_name += f"_val{val_eval_avg:+.4f}"
                checkpoint_path = checkpoint_dir / f"{ckpt_name}.pt"
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": agent.model.state_dict(),
                        "policy_head_state_dict": agent.policy_head.state_dict(),
                        "optimizer_state_dict": agent.optimizer.state_dict(),
                        "epsilon": epsilon,
                        "config": {
                            "seq_len": seq_len,
                            "cash": cash,
                            "max_trades": max_trades,
                        },
                    },
                    checkpoint_path,
                )
                _maybe_save_training_plot(
                    checkpoint_dir=checkpoint_dir,
                    prefix=checkpoint_prefix,
                    history=history,
                )

    return agent


def evaluate_agent(
    agent: MarketRLAgent,
    episodes: Sequence[MarketEpisode],
    epsilon: float = 0.0,
) -> Tuple[float, float, Dict[str, float]]:
    """
    Evaluate a trained agent on the provided episodes.

    Returns:
        total_reward: Sum of rewards across all episodes.
        average_reward: Mean reward per episode.
        per_episode: Mapping from ticker to episode reward.
    """
    if not episodes:
        raise ValueError("No episodes provided for evaluation.")

    total_reward = 0.0
    per_episode: Dict[str, float] = {}

    for episode in episodes:
        episode = episode.to(agent.device, move_features=True)
        state = episode.reset()
        done = False
        episode_reward = 0.0

        while not done:
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, done = episode.step(action)
            episode_reward += reward
            if next_state is not None:
                state = next_state

        total_reward += episode_reward
        per_episode[episode.ticker] = episode_reward

    average_reward = total_reward / max(len(episodes), 1)
    return total_reward, average_reward, per_episode


__all__ = [
    "train_agent",
    "evaluate_agent",
    "MarketDataset",
    "MarketEpisode",
    "_parse_timestamp",
]
from time import perf_counter
