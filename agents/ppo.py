"""PPO-Clip for DinoEnv, using PyTorch."""

from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from env.dino import OBSERVATION_SCALES, Action

from .base import PolicyFn


@dataclass(frozen=True)
class PPOConfig:
    hidden_dims: tuple[int, ...] = (128, 128)
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    batch_size: int = 64
    epochs: int = 10

    def __post_init__(self) -> None:
        if not self.hidden_dims or min(self.hidden_dims) <= 0:
            raise ValueError("hidden_dims must contain positive layer sizes")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma and gae_lambda must be between 0 and 1")
        if not 0 < self.clip_range < 1:
            raise ValueError("clip_range must be between 0 and 1, exclusive")
        if not all(isfinite(value) and value > 0 for value in (self.learning_rate, self.max_grad_norm)):
            raise ValueError("learning_rate and max_grad_norm must be positive and finite")
        if not all(isfinite(value) and value >= 0 for value in (self.entropy_coef, self.value_coef)):
            raise ValueError("entropy_coef and value_coef must be nonnegative and finite")


class ActorCritic(nn.Module):
    """Network with shared layers and two heads for actions and values."""

    def __init__(self, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = len(OBSERVATION_SCALES)
        for width in hidden_dims:
            layer = nn.Linear(in_dim, width)
            nn.init.orthogonal_(layer.weight, gain=sqrt(2))
            nn.init.zeros_(layer.bias)
            layers.extend((layer, nn.Tanh()))
            in_dim = width
        self.encoder = nn.Sequential(*layers)
        self.actor = nn.Linear(in_dim, len(Action))
        self.critic = nn.Linear(in_dim, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(observations)
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def predict(self, observation: np.ndarray) -> int:
        """Pick the most likely action for evaluation."""
        inputs = torch.as_tensor(observation, dtype=torch.float32, device=self.actor.weight.device)
        logits, _ = self(inputs)
        return int(logits.argmax(dim=-1).item())


@dataclass(frozen=True, slots=True)
class RolloutStep:
    observation: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool


def _generalized_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    # Use the final observation's value at the time limit. Stop the trace at each reset.
    deltas = rewards + gamma * np.where(terminated, 0.0, next_values) - values
    continues = ~(terminated | truncated)
    advantages = np.empty_like(deltas)
    discount = gamma * gae_lambda
    trace = 0.0
    for index in reversed(range(len(deltas))):
        trace = deltas[index] + discount * continues[index] * trace
        advantages[index] = trace
    return advantages


class PPOAgent:
    """Sample actions and update the policy after each rollout."""

    def __init__(self, config: PPOConfig, *, seed: int = 0, device: str = "cpu") -> None:
        self.config = config
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.model = ActorCritic(config.hidden_dims).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

    @torch.no_grad()
    def sample(self, observation: np.ndarray) -> tuple[int, float, float]:
        inputs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        logits, value = self.model(inputs)
        log_probs = logits.log_softmax(dim=-1)
        action = int(torch.multinomial(log_probs.exp(), 1).item())
        return action, float(log_probs[action].item()), float(value.item())

    def update(self, rollout: list[RolloutStep]) -> None:
        observations = torch.as_tensor(
            np.stack([step.observation for step in rollout]), device=self.device
        )
        next_observations = torch.as_tensor(
            np.stack([step.next_observation for step in rollout]), device=self.device
        )
        actions = torch.tensor([step.action for step in rollout], device=self.device)
        old_log_probs = torch.tensor(
            [step.log_prob for step in rollout], dtype=torch.float32, device=self.device
        )
        values = np.asarray([step.value for step in rollout], dtype=np.float32)
        rewards = np.asarray([step.reward for step in rollout], dtype=np.float32)
        terminated = np.asarray([step.terminated for step in rollout], dtype=np.bool_)
        truncated = np.asarray([step.truncated for step in rollout], dtype=np.bool_)
        with torch.no_grad():
            _, next_values = self.model(next_observations)
        estimates = _generalized_advantages(
            rewards, values, next_values.cpu().numpy(), terminated, truncated,
            gamma=self.config.gamma, gae_lambda=self.config.gae_lambda,
        )
        returns = torch.as_tensor(estimates + values, device=self.device)
        advantages = torch.as_tensor(estimates, device=self.device)
        if len(rollout) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        for _ in range(self.config.epochs):
            indices = torch.randperm(len(rollout), device=self.device)
            for batch in indices.split(self.config.batch_size):
                logits, predicted_values = self.model(observations[batch])
                distribution = Categorical(logits=logits)
                ratio = (distribution.log_prob(actions[batch]) - old_log_probs[batch]).exp()
                clipped_ratio = ratio.clamp(1 - self.config.clip_range, 1 + self.config.clip_range)
                batch_advantages = advantages[batch]
                policy_loss = -torch.minimum(ratio * batch_advantages, clipped_ratio * batch_advantages).mean()
                value_loss = F.mse_loss(predicted_values, returns[batch])
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()

    def save(self, path: Path, *, step: int, dev_metrics: dict) -> None:
        """Save the policy weights and dev score."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algo": "ppo",
            "config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
            "train_seed": self.seed,
            "step": step,
            "dev_metrics": dev_metrics,
        }
        with TemporaryDirectory(dir=path.parent) as directory:
            temp_path = Path(directory) / path.name
            torch.save(payload, temp_path)
            temp_path.replace(path)


def load_ppo_policy(path: str | Path, *, device: str = "cpu") -> PolicyFn:
    """Load a saved PPO policy for the shared evaluator."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("algo") != "ppo":
        raise ValueError(f"{path} is not a PPO checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(tuple(payload["config"]["hidden_dims"]))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    return model.predict
