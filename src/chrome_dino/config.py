"""Experiment options shared by the Gym wrapper, tools and replay."""

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .simulation import GameState


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    max_steps: int = 18_000

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")


@dataclass(frozen=True, slots=True)
class Rewards:
    survival: float = 0.02
    distance_per_pixel: float = 0.001
    collision: float = -5.0

    def __post_init__(self) -> None:
        for value in (self.survival, self.distance_per_pixel, self.collision):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("reward settings must be finite numbers")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    reward: Rewards = field(default_factory=Rewards)

    @classmethod
    def from_mapping(
        cls,
        *,
        episode: dict | None = None,
        reward: dict | None = None,
    ) -> "ExperimentConfig":
        return cls(
            EpisodeConfig(**({} if episode is None else episode)),
            Rewards(**({} if reward is None else reward)),
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("rb") as file:
            return cls.from_mapping(**tomllib.load(file))


def end_reason(state: GameState, config: ExperimentConfig) -> str | None:
    if state.crashed:
        return "collision"
    if state.frame >= config.episode.max_steps:
        return "step_limit"
    return None


def step_reward(state: GameState, previous_distance: float, rewards: Rewards) -> float:
    if state.crashed:
        return float(rewards.collision)
    return float(
        rewards.survival + rewards.distance_per_pixel * (state.distance - previous_distance)
    )
