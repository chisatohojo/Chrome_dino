"""Online and target networks with uniform replay for DQN and Double DQN."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

INPUTS = 27
ACTIONS = 3
ALGORITHMS = ("dqn", "double_dqn")
EXPLORATION_DEFAULTS = {
    "exploration_mode": "per_tick",
    "hold_min": 1,
    "hold_max": 12,
    "epsilon_basis": "target_tick_fraction",
}
REPLAY_DEFAULTS = {
    "replay_mode": "uniform",
    "priority_alpha": 0.6,
    "priority_beta_initial": 0.4,
    "priority_beta_final": 1.0,
    "priority_epsilon": 0.00001,
    "priority_beta_updates": 247_500,
}


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 0.0003
    gamma: float = 0.99
    capacity: int = 200_000
    warmup: int = 10_000
    batch: int = 64
    update_every: int = 4
    target_every: int = 2000
    clip_norm: float = 10.0
    epsilon_initial: float = 1.0
    epsilon_final: float = 0.05
    epsilon_decay: int = 500_000
    environments: int = 2
    inference_sync_updates: int = 1
    algorithm: str = "dqn"
    exploration_mode: str = "per_tick"
    hold_min: int = 1
    hold_max: int = 12
    epsilon_basis: str = "target_tick_fraction"
    replay_mode: str = "uniform"
    priority_alpha: float = 0.6
    priority_beta_initial: float = 0.4
    priority_beta_final: float = 1.0
    priority_epsilon: float = 0.00001
    priority_beta_updates: int = 247_500

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"unknown DQN algorithm: {self.algorithm!r}")
        if (
            self.replay_mode not in ("uniform", "prioritized")
            or not 0 <= self.priority_alpha <= 1
            or not 0 <= self.priority_beta_initial <= self.priority_beta_final <= 1
            or not np.isfinite(self.priority_epsilon)
            or self.priority_epsilon <= 0
            or type(self.priority_beta_updates) is not int
            or self.priority_beta_updates < 2
        ):
            raise ValueError("invalid replay priority configuration")
        if (
            self.exploration_mode not in ("per_tick", "action_hold")
            or self.epsilon_basis != "target_tick_fraction"
        ):
            raise ValueError("invalid exploration mode or epsilon basis")
        if (
            type(self.hold_min) is not int
            or type(self.hold_max) is not int
            or not 1 <= self.hold_min <= self.hold_max
        ):
            raise ValueError("invalid hold duration range")
        integers = (
            self.capacity,
            self.batch,
            self.update_every,
            self.target_every,
            self.epsilon_decay,
            self.environments,
            self.inference_sync_updates,
        )
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("positive integer DQN sizes and intervals required")
        if type(self.warmup) is not int or self.warmup < 0 or self.capacity < self.batch:
            raise ValueError("invalid warm-up or replay capacity")
        if not (0 <= self.epsilon_final <= self.epsilon_initial <= 1 and 0 <= self.gamma <= 1):
            raise ValueError("invalid discount or epsilon range")
        if not all(np.isfinite(v) and v > 0 for v in (self.learning_rate, self.clip_norm)):
            raise ValueError("invalid learning rate or clip norm")

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as file:
            return cls(**tomllib.load(file)["dqn"])

    def epsilon(self, steps: int) -> float:
        fraction = min(1.0, max(0, steps - self.warmup) / self.epsilon_decay)
        return self.epsilon_initial + fraction * (self.epsilon_final - self.epsilon_initial)

    def beta(self, completed_updates: int) -> float:
        last = self.priority_beta_updates - 1
        if completed_updates >= last:
            return self.priority_beta_final
        return self.priority_beta_initial + max(0, completed_updates) / last * (
            self.priority_beta_final - self.priority_beta_initial
        )


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(INPUTS, 64)
        self.second = nn.Linear(64, 64)
        self.output = nn.Linear(64, ACTIONS)

    def activations(self, inputs):
        first = self.first(inputs).relu()
        second = self.second(first).relu()
        return first, second, self.output(second)

    def forward(self, inputs):
        return self.activations(inputs)[-1]


class Batch(NamedTuple):
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class Replay:
    """Preallocated physical ring; the logical size and write cursor are independent."""

    replay_mode = "uniform"

    def __init__(self, capacity: int, seed: int):
        if capacity < 1:
            raise ValueError("positive replay capacity required")
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.rng = np.random.default_rng(seed)
        self.arrays = {
            "obs": np.empty((capacity, INPUTS), dtype=np.float32),
            "actions": np.empty(capacity, dtype=np.int64),
            "rewards": np.empty(capacity, dtype=np.float32),
            "next_obs": np.empty((capacity, INPUTS), dtype=np.float32),
            "terminated": np.empty(capacity, dtype=np.bool_),
            "truncated": np.empty(capacity, dtype=np.bool_),
        }

    def append(self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool):
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer")
        if not 0 <= action < ACTIONS:
            raise ValueError("action out of range")
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(
            truncated, (bool, np.bool_)
        ):
            raise TypeError("episode flags must be booleans")
        obs, next_obs = (np.asarray(x, dtype=np.float32) for x in (obs, next_obs))
        reward = np.float32(reward)
        if obs.shape != (INPUTS,) or next_obs.shape != (INPUTS,):
            raise ValueError("wrong observation shape")
        if not (np.isfinite(obs).all() and np.isfinite(next_obs).all() and np.isfinite(reward)):
            raise ValueError("non-finite transition")
        for target, value in zip(
            self.arrays.values(),
            (obs, action, reward, next_obs, terminated, truncated),
            strict=True,
        ):
            target[self.cursor] = value
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, count: int, device="cpu") -> Batch:
        if not 1 <= count <= self.size:
            raise ValueError("batch exceeds available replay")
        indices = self.rng.integers(self.size, size=count)
        return Batch(
            *(torch.from_numpy(array[indices]).to(device) for array in self.arrays.values())
        )

    def snapshot(self):
        return {
            "size": self.size,
            "cursor": self.cursor,
            "capacity": self.capacity,
            "rng": self.rng.bit_generator.state,
            "arrays": {
                key: torch.from_numpy(array[: self.size]) for key, array in self.arrays.items()
            },
        }

    def restore(self, snapshot):
        if snapshot.get("replay_mode", "uniform") != self.replay_mode:
            raise ValueError("replay mode mismatch")
        if self.capacity != snapshot["capacity"]:
            raise ValueError("replay capacity mismatch")
        self.size, self.cursor = snapshot["size"], snapshot["cursor"]
        self.rng.bit_generator.state = snapshot["rng"]
        for key, array in self.arrays.items():
            array[: self.size] = snapshot["arrays"][key].cpu().numpy()


@torch.no_grad()
def dqn_target(target: nn.Module, batch: Batch, gamma: float):
    future = target(batch.next_obs).amax(dim=1)
    return batch.rewards + gamma * future * (~batch.terminated)


@torch.no_grad()
def double_dqn_target(online: nn.Module, target: nn.Module, batch: Batch, gamma: float):
    actions = online(batch.next_obs).argmax(dim=1, keepdim=True)
    future = target(batch.next_obs).gather(1, actions).squeeze(1)
    return batch.rewards + gamma * future * (~batch.terminated)


def weighted_huber(q, expected, weights):
    return (F.smooth_l1_loss(q, expected, reduction="none") * weights).mean()


class DQN:
    def __init__(
        self,
        config: DQNConfig,
        initialization: int,
        device="cpu",
        *,
        network=QNetwork,
        actor_device="cpu",
    ):
        self.config = config
        self.device = torch.device(device)
        self.actor_device = torch.device(actor_device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization)
            self.online = network().to(self.device)
            self.target = network().to(self.device)
            self.actor = (
                self.online
                if self.device == self.actor_device
                else network().to(self.actor_device).eval()
            )
        self.target.eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=config.learning_rate, foreach=True
        )
        self.updates = 0
        self.sync_target()
        self.sync_actor()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def sync_actor(self):
        if self.actor is not self.online:
            self.actor.load_state_dict(self.online.state_dict())

    def update(
        self,
        batch: Batch,
        measure=False,
        *,
        observe_gradient=None,
        importance=None,
        update_priorities=None,
    ):
        if self.config.algorithm == "double_dqn":
            expected = double_dqn_target(self.online, self.target, batch, self.config.gamma)
        else:
            expected = dqn_target(self.target, batch, self.config.gamma)
        logits = self.online(batch.obs)
        q = logits.gather(1, batch.actions[:, None]).squeeze(1)
        loss = (
            F.smooth_l1_loss(q, expected)
            if importance is None
            else weighted_huber(q, expected, importance)
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            self.online.parameters(),
            self.config.clip_norm,
            error_if_nonfinite=True,
        )
        if observe_gradient is not None:
            observe_gradient(float(norm))
        self.optimizer.step()
        if update_priorities is not None:
            update_priorities((expected - q.detach()).cpu().numpy())
        self.updates += 1
        if self.updates % self.config.target_every == 0:
            self.sync_target()
        if self.updates % self.config.inference_sync_updates == 0:
            self.sync_actor()
        if measure:
            metrics = {
                "loss": float(loss.detach()),
                "q_mean": float(logits.detach().mean()),
                "q_max": float(logits.detach().max()),
                "grad_norm": float(norm),
                "q_values": logits.detach().cpu().flatten()[::8].tolist(),
            }
            if observe_gradient is not None:
                metrics.update(
                    batch_q=logits.detach().cpu().flatten().tolist(),
                    bellman=expected.cpu().tolist(),
                    td_error=(q.detach() - expected).cpu().tolist(),
                )
            if importance is not None:
                metrics["unweighted_loss"] = float(F.smooth_l1_loss(q.detach(), expected))
            return metrics
        return None


def choose(
    actor: nn.Module,
    observations: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
    *,
    device: torch.device | str = "cpu",
):
    explored = rng.random(len(observations)) < epsilon
    actions = np.empty(len(explored), dtype=np.int64)
    if explored.any():
        actions[explored] = rng.integers(ACTIONS, size=int(explored.sum()))
    if not explored.all():
        with torch.inference_mode():
            batch = torch.from_numpy(observations[~explored]).to(device)
            actions[~explored] = actor(batch).argmax(1).cpu().numpy()
    return actions, explored
