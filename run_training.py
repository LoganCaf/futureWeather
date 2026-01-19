"""
CLI entry point for training and evaluating the WeatherGamble market agent.

Example:
    python3 run_training.py --epochs 5 --seq-len 20
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import torch

from agents.rl_agent import MarketRLAgent
from training import MarketDataset, MarketEpisode, evaluate_agent, train_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WeatherGamble RL agent.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("kalshistartercodepython/data/weather_markets.db"),
        help="Path to the SQLite database populated by getData.py.",
    )
    parser.add_argument(
        "--series-ticker",
        type=str,
        default="KXHIGHDEN",
        help="Kalshi series ticker to train on.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=20,
        help="Number of trades per observation window.",
    )
    parser.add_argument(
        "--cash",
        type=float,
        default=5.0,
        help="Maximum dollar exposure per market episode.",
    )
    parser.add_argument(
        "--max-trades",
        type=int,
        default=-1,
        help="Limit trades per episode (use latest N); set to <=0 to disable.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=4000,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Replay buffer batch size.",
    )
    parser.add_argument(
        "--epsilon-start",
        type=float,
        default=1.0,
        help="Initial epsilon for epsilon-greedy policy.",
    )
    parser.add_argument(
        "--epsilon-end",
        type=float,
        default=0.05,
        help="Minimum epsilon after decay.",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of episodes used for training (rest for validation).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device string (e.g., 'cuda', 'cpu'). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default="checkpoints",
        help="Directory to store epoch checkpoints (one file per epoch).",
    )
    parser.add_argument(
        "--checkpoint-prefix",
        type=str,
        default="market_agent",
        help="Filename prefix for checkpoint files.",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Directory to store PyTorch profiler traces; profiling disabled when omitted.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1000,
        help="Number of market episodes to advance in parallel during training.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=10,
        help="Run evaluation/checkpointing every N epochs (<=0 disables).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=5716,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a checkpoint file to resume training from.",
    )
    return parser.parse_args()


def split_episodes(
    dataset: MarketDataset, train_split: float
) -> Tuple[List[MarketEpisode], List[MarketEpisode]]:
    episodes = list(dataset.episodes)
    if len(episodes) < 2:
        return episodes, []

    train_split = min(max(train_split, 0.0), 1.0)
    split_idx = int(len(episodes) * train_split)
    split_idx = min(max(split_idx, 1), len(episodes) - 1)
    train_eps = episodes[:split_idx]
    val_eps = episodes[split_idx:]
    return train_eps, val_eps


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else None

    max_trades = args.max_trades if args.max_trades and args.max_trades > 0 else None

    dataset = MarketDataset(
        db_path=args.db_path,
        series_ticker=args.series_ticker,
        seq_len=args.seq_len,
        cash=args.cash,
        max_trades=max_trades,
    )

    train_eps, val_eps = split_episodes(dataset, args.train_split)
    print(
        f"Loaded {len(dataset.episodes)} episodes "
        f"(train={len(train_eps)}, val={len(val_eps)})"
    )

    input_dim = dataset.feature_dim
    agent = MarketRLAgent(input_dim=input_dim, device=device)
    start_epoch = 0
    epsilon_start = args.epsilon_start

    if args.resume_from and args.resume_from.exists():
        print(f"Resuming training from checkpoint: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device)
        agent.model.load_state_dict(checkpoint["model_state_dict"])
        agent.target_model.load_state_dict(checkpoint["model_state_dict"])
        agent.policy_head.load_state_dict(checkpoint["policy_head_state_dict"])
        agent.target_policy_head.load_state_dict(checkpoint["policy_head_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        epsilon_start = checkpoint["epsilon"]
        print(f"Resuming from epoch {start_epoch + 1} with epsilon {epsilon_start:.3f}")

    trained_agent = train_agent(
        agent=agent,
        train_episodes=train_eps,
        seq_len=args.seq_len,
        cash=args.cash,
        max_trades=max_trades,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        batch_size=args.batch_size,
        epsilon_start=epsilon_start,
        epsilon_end=args.epsilon_end,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_prefix=args.checkpoint_prefix,
        profile_dir=args.profile_dir,
        num_envs=args.num_envs,
        val_episodes=val_eps,
        eval_every=args.eval_every,
    )

    train_total, train_avg, _ = evaluate_agent(trained_agent, train_eps, epsilon=0.0)
    print(f"Train reward: total={train_total:.2f}, avg={train_avg:.4f}")

    if val_eps:
        val_total, val_avg, val_detail = evaluate_agent(agent, val_eps, epsilon=0.0)
        print(f"Validation reward: total={val_total:.2f}, avg={val_avg:.4f}")
        top_markets = sorted(val_detail.items(), key=lambda kv: kv[1], reverse=True)[:5]
        print("Top validation markets:")
        for ticker, reward in top_markets:
            print(f"  {ticker}: reward={reward:.2f}")
    else:
        print("Validation set empty; skipping validation evaluation.")


if __name__ == "__main__":
    main()
