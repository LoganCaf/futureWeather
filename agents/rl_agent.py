"""
Reinforcement learning agent scaffolding for WeatherGamble.

The agent wraps the PredictionTransformer, providing hooks for action selection,
experience storage, and policy updates. Only the high-level structure is filled in;
training logic can be customized for specific market dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, List, Optional, Tuple

import torch
from torch import Tensor, nn, optim, autocast
from torch.amp import GradScaler

from models.transformer import PredictionTransformer


class DuelingHead(nn.Module):
    """Dueling architecture that splits value and advantage estimation."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or input_dim
        self.advantage = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.value = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        advantage = self.advantage(inputs)
        value = self.value(inputs)
        advantage = advantage - advantage.mean(dim=-1, keepdim=True)
        return value + advantage


MARKETS_PER_EPISODE = 6
_ACTION_TYPES: Tuple[str, ...] = ("buy_yes", "sell_yes", "buy_no", "sell_no")
_ACTION_MEMBERS = {}
for _market_idx in range(MARKETS_PER_EPISODE):
    base = _market_idx * len(_ACTION_TYPES)
    for offset, action_name in enumerate(_ACTION_TYPES):
        enum_name = f"{action_name.upper()}_{_market_idx}"
        _ACTION_MEMBERS[enum_name] = base + offset
_ACTION_MEMBERS["WAIT"] = MARKETS_PER_EPISODE * len(_ACTION_TYPES)


class MarketAction(IntEnum):
    """Discrete action space for the prediction market agent."""

    locals().update(_ACTION_MEMBERS)  # type: ignore[misc]

    @classmethod
    def from_components(cls, market_idx: int, action_name: str) -> "MarketAction":
        if action_name not in _ACTION_TYPES:
            raise ValueError(f"Unknown action type '{action_name}'.")
        if not (0 <= market_idx < MARKETS_PER_EPISODE):
            raise IndexError(f"Market index {market_idx} out of range (0-{MARKETS_PER_EPISODE-1}).")
        base = market_idx * len(_ACTION_TYPES)
        return cls(base + _ACTION_TYPES.index(action_name))

    def to_components(self) -> Tuple[Optional[int], Optional[str]]:
        if self == MarketAction.WAIT:
            return None, None
        value = int(self)
        market_idx = value // len(_ACTION_TYPES)
        action_name = _ACTION_TYPES[value % len(_ACTION_TYPES)]
        return market_idx, action_name


@dataclass
class Transition:
    """Single experience tuple used for off-policy updates."""

    state: Tensor
    action: Tensor
    reward: float
    next_state: Tensor
    done: bool


@dataclass
class ReplayBuffer:
    """
    Minimal replay buffer implementation.

    For a production-ready system you would want to handle GPU pinning, sampling
    strategies, and distributed collection, but this keeps the API approachable.
    """

    capacity: int
    _storage: List[Transition] = field(default_factory=list)

    def push(self, transition: Transition) -> None:
        if len(self._storage) >= self.capacity:
            self._storage.pop(0)
        self._storage.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        indices = torch.randint(0, len(self._storage), (batch_size,))
        return [self._storage[i] for i in indices]

    def __len__(self) -> int:
        return len(self._storage)


class MarketRLAgent:
    """
    Baseline RL agent that uses a Transformer to score actions.

    The agent exposes three key methods:
    * `select_action`: produce an action given an observation sequence.
    * `store_transition`: append an experience to the replay buffer.
    * `update`: run a single optimization step using sampled experiences.

    The default implementation resembles a DQN-style setup, but you can adapt it
    for policy gradients, actor-critic, or other algorithms.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: Optional[int] = None,
        model: Optional[nn.Module] = None,
        lr: float = 1e-6,
        tau: float = 0.005,
        gamma: float = 0.99,
        buffer_capacity: int = 200_000,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_enabled = self.device.type == "cuda"

        if action_dim is None:
            action_dim = len(MarketAction.__members__)

        self.model = model or PredictionTransformer(input_dim=input_dim)
        self.model.to(self.device)

        model_dim = getattr(self.model, "model_dim", 128)
        # Dueling head splits value/advantage estimation for improved stability.
        self.policy_head = DuelingHead(model_dim, action_dim).to(self.device)

        # Target network for stable Q-learning updates.
        self.target_model = model or PredictionTransformer(input_dim=input_dim)
        self.target_model.to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_policy_head = DuelingHead(model_dim, action_dim).to(self.device)
        self.target_policy_head.load_state_dict(self.policy_head.state_dict())

        # Optimizer coordinates updates across both the transformer and policy head.
        # AdamW with amsgrad is often more stable for Transformers.
        self.optimizer = optim.AdamW(
            list(self.model.parameters()) + list(self.policy_head.parameters()),
            lr=lr,
            amsgrad=True,
        )
        self.gamma = gamma
        self.tau = tau

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        self.loss_fn = nn.MSELoss()
        self.scaler = GradScaler(enabled=self.amp_enabled)

    def select_action(self, state: Tensor, epsilon: float = 0.1) -> MarketAction:
        """
        Epsilon-greedy action selection.

        Args:
            state: Tensor with shape (seq_len, input_dim) or (1, seq_len, input_dim).
            epsilon: Probability of sampling a random action.
        """
        actions = self.select_action_batch(state, epsilon=epsilon)
        return MarketAction(int(actions.item()))

    def select_action_batch(self, state_batch: Tensor, epsilon: float = 0.1) -> Tensor:
        """
        Batched epsilon-greedy action selection.

        Args:
            state_batch: Tensor with shape (batch, seq_len, input_dim) or (seq_len, input_dim).
            epsilon: Probability of sampling a random action.
        """
        self.model.eval()
        with torch.inference_mode(), autocast(device_type="cuda", enabled=self.amp_enabled):
            if state_batch.dim() == 2:
                state_batch = state_batch.unsqueeze(0)
            state_batch = state_batch.to(self.device, non_blocking=True)
            embeddings = self.model(state_batch)
            q_values = self.policy_head(embeddings)

        greedy_actions = torch.argmax(q_values, dim=-1)
        if epsilon <= 0.0:
            return greedy_actions.cpu()

        exploration_mask = torch.rand(greedy_actions.size(0), device=self.device) < epsilon
        random_actions = torch.randint(
            0, q_values.size(-1), (greedy_actions.size(0),), device=self.device
        )
        return torch.where(exploration_mask, random_actions, greedy_actions).cpu()

    def store_transition(self, transition: Transition) -> None:
        """Add a new experience to the replay buffer."""
        self.replay_buffer.push(transition)

    def update(self, batch_size: int = 32) -> Optional[float]:
        """
        Perform a single gradient step from replayed experiences.

        Returns:
            The scalar loss value, or None if not enough data is available.
        """
        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)
        batch = self._collate(batch)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        amp_enabled = self.scaler.is_enabled()
        with autocast(device_type="cuda", enabled=amp_enabled):
            # Estimate Q-values for current states.
            embeddings = self.model(batch["state"])
            q_values = self.policy_head(embeddings)

            with torch.no_grad():
                with autocast(device_type="cuda", enabled=amp_enabled):
                    next_online_embeddings = self.model(batch["next_state"])
                    next_online_q = self.policy_head(next_online_embeddings)
                    next_actions = next_online_q.argmax(dim=-1, keepdim=True)

                    next_target_embeddings = self.target_model(batch["next_state"])
                    next_target_q = self.target_policy_head(next_target_embeddings)
                    max_next_q = next_target_q.gather(1, next_actions).squeeze(-1)
                    targets = batch["reward"] + (1.0 - batch["done"]) * self.gamma * max_next_q

            targets = targets.detach()

            # Gather Q-values of the actions that were actually taken.
            action_q = q_values.gather(1, batch["action"])
            loss = self.loss_fn(action_q.squeeze(-1), targets)

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self._soft_update_target_network()

        return float(loss.item())

    def _soft_update_target_network(self) -> None:
        """Apply a soft update to the target network weights."""
        for target_param, policy_param in zip(self.target_model.parameters(), self.model.parameters()):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )
        for target_param, policy_param in zip(
            self.target_policy_head.parameters(), self.policy_head.parameters()
        ):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )

    def _collate(self, transitions: Iterable[Transition]) -> dict:
        """
        Convert a list of Transition objects into batched tensors.

        Keeping this logic separate makes it easier to swap in a vectorized env
        or integrate n-step returns later.
        """
        state_tensor = torch.stack([t.state for t in transitions]).to(self.device)
        action_tensor = torch.stack([t.action for t in transitions]).long().to(self.device)
        reward_tensor = torch.tensor(
            [t.reward for t in transitions], device=self.device, dtype=torch.float32
        )
        next_state_tensor = torch.stack([t.next_state for t in transitions]).to(self.device)
        done_tensor = torch.tensor(
            [t.done for t in transitions], device=self.device, dtype=torch.float32
        )

        return {
            "state": state_tensor,
            "action": action_tensor.unsqueeze(-1),
            "reward": reward_tensor,
            "next_state": next_state_tensor,
            "done": done_tensor,
        }


__all__ = ["MarketRLAgent", "ReplayBuffer", "Transition", "MarketAction", "MARKETS_PER_EPISODE"]
