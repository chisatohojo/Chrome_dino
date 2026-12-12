"""Policies whose only runtime input is the public numeric observation."""

import random
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

from .controls import Action


@dataclass(frozen=True)
class VisibleObstacle:
    gap: float
    width: float
    height: float
    altitude: float
    speed: float
    flying: bool


def visible(observation: np.ndarray) -> list[VisibleObstacle]:
    result = []
    for base in (9, 18):
        present, gap, width, height, altitude, speed, _, _, flying = observation[base : base + 9]
        if present:
            result.append(
                VisibleObstacle(
                    float(gap * 600),
                    float(width * 600),
                    float(height * 150),
                    float(altitude * 150),
                    float(speed * 14),
                    bool(flying),
                )
            )
    return result


@dataclass
class Agent:
    identifier: ClassVar[str]
    version: ClassVar[str] = "1"

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def act(self, observation: np.ndarray) -> Action:
        raise NotImplementedError

    def spec(self) -> dict:
        return {"id": self.identifier, "version": self.version, "config": asdict(self)}


class NoopAgent(Agent):
    identifier = "noop"

    def act(self, observation: np.ndarray) -> Action:
        return Action.NOOP


class RandomAgent(Agent):
    identifier = "random"

    def act(self, observation: np.ndarray) -> Action:
        return Action(self.rng.randrange(3))


@dataclass
class RandomHoldAgent(RandomAgent):
    identifier = "random_hold"
    min_ticks: int = 1
    max_ticks: int = 12

    def __post_init__(self):
        if not 1 <= self.min_ticks <= self.max_ticks:
            raise ValueError("holding limits must satisfy 1 <= min_ticks <= max_ticks")

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.remaining = 0
        self.held = Action.NOOP

    def act(self, observation: np.ndarray) -> Action:
        if not self.remaining:
            self.held = super().act(observation)
            self.remaining = self.rng.randint(self.min_ticks, self.max_ticks)
        self.remaining -= 1
        return self.held


@dataclass
class RuleV1(Agent):
    identifier = "rule_v1"
    jump_distance: float = 92.0
    duck_distance: float = 55.0

    def act(self, observation: np.ndarray) -> Action:
        obstacles = visible(observation)
        if observation[3]:
            return Action.JUMP
        if not obstacles:
            return Action.NOOP
        obstacle = obstacles[0]
        if obstacle.flying and obstacle.altitude >= 40:
            return Action.NOOP
        if obstacle.flying and obstacle.altitude >= 18:
            return Action.DUCK if obstacle.gap <= self.duck_distance else Action.NOOP
        if not observation[6] and obstacle.gap <= self.jump_distance:
            return Action.JUMP
        return Action.NOOP


@dataclass
class RuleV2(Agent):
    identifier = "rule_v2"
    jump_ticks: float = 9.5
    tall_ticks: float = 11.0
    wide_extra_ticks: float = 1.2
    duck_ticks: float = 6.0
    dive_ticks: float = 10.0
    short_height: float = 32.0

    def act(self, observation: np.ndarray) -> Action:
        speed = float(observation[0] * 14)
        height, velocity = float(observation[1] * 150), float(observation[2] * 16)
        airborne, _, diving, held_jump, held_down, release_ready = observation[3:9]
        obstacles = [
            (item, item.gap / max(item.speed, speed * 0.7, 0.01))
            for item in visible(observation)
            if item.gap + item.width > -37
        ]
        if airborne:
            passed = bool(obstacles and obstacles[0][0].gap + obstacles[0][0].width < -30)
            next_item = obstacles[int(passed) :]
            if diving or (
                velocity <= 0
                and height > 15
                and next_item
                and next_item[0][0].flying
                and next_item[0][0].altitude >= 18
                and next_item[0][1] < self.dive_ticks
            ):
                return Action.DUCK
            if held_down:
                return Action.NOOP
            if held_jump and release_ready and velocity > 5 and obstacles:
                first = obstacles[0][0]
                if not first.flying and first.height <= self.short_height and first.width <= 26:
                    return Action.NOOP
            return Action.JUMP if held_jump else Action.NOOP
        for item, ticks in obstacles:
            if item.flying and item.altitude >= 40:
                continue
            if item.flying and item.altitude >= 18:
                return Action.DUCK if ticks <= self.duck_ticks else Action.NOOP
            lead = self.tall_ticks if item.height >= 45 else self.jump_ticks
            lead += self.wide_extra_ticks if item.width >= 48 else 0
            return Action.JUMP if ticks <= lead and not held_jump else Action.NOOP
        return Action.NOOP


AGENTS = {cls.identifier: cls for cls in (NoopAgent, RandomAgent, RandomHoldAgent, RuleV1, RuleV2)}
