"""Gymnasium adapter and bounded observations for Mesa Runner."""

from itertools import islice
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from .config import ExperimentConfig, end_reason, step_reward
from .controls import ACTION_KEYS, Action
from .simulation import (
    BIRD_CLEARANCES,
    BIRD_OFFSETS,
    FPS,
    MAX_SPEED,
    RUNNER_WIDTH,
    RUNNER_X,
    SHAPES,
    WIDTH,
    GameState,
    Kind,
    Simulator,
)

OBSERVATION_SIZE = 23
HEIGHT_SCALE = 110
VELOCITY_SCALE = 950
OBSTACLE_WIDTH_SCALE = 2 * max(
    shape.width for shape in SHAPES.values() if shape.pair_at < MAX_SPEED
)
OBSTACLE_HEIGHT_SCALE = max(shape.height for shape in SHAPES.values())
OBSERVATION_LOW = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
OBSERVATION_LOW[2] = -1
OBSERVATION_HIGH = np.ones(OBSERVATION_SIZE, dtype=np.float32)


def observe(state: GameState) -> np.ndarray:
    runner = state.runner
    values = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    values[:5] = (
        state.speed / MAX_SPEED,
        min(1, runner.height / HEIGHT_SCALE),
        max(-1, min(1, runner.velocity / VELOCITY_SCALE)),
        runner.jumping,
        runner.ducking,
    )
    for slot, obstacle in enumerate(islice(state.upcoming(), 2)):
        index = 5 + slot * 9
        gap = max(0.0, obstacle.x - (RUNNER_X + RUNNER_WIDTH))
        values[index : index + 6] = (
            1.0,
            gap / WIDTH,
            obstacle.width / OBSTACLE_WIDTH_SCALE,
            obstacle.height / OBSTACLE_HEIGHT_SCALE,
            obstacle.clearance / max(BIRD_CLEARANCES),
            (state.speed + obstacle.speed_offset) / (MAX_SPEED + max(BIRD_OFFSETS)),
        )
        values[index + 6 + int(obstacle.kind) - int(Kind.SMALL_CACTUS)] = 1.0
    return values


class RunnerEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        config: ExperimentConfig | None = None,
        render_mode: str | None = None,
        debug: bool = False,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unknown render mode {render_mode!r}")
        self.config = config if config is not None else ExperimentConfig()
        self.render_mode = render_mode
        self.debug = debug
        self.action_space = gym.spaces.Discrete(len(Action))
        self.observation_space = gym.spaces.Box(OBSERVATION_LOW.copy(), OBSERVATION_HIGH.copy())
        self.simulator = Simulator()
        self._renderer = None
        self._needs_reset = True
        self._high_score = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        sim_seed = int(self.np_random.bit_generator.random_raw()) if seed is None else seed
        state = self.simulator.reset(sim_seed)
        self._needs_reset = False
        if self.render_mode == "human":
            self.render()
        return observe(state), self._info(state, None)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._needs_reset:
            raise gym.error.ResetNeeded("reset must be called before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        distance_before = self.simulator.state.distance
        state = self.simulator.step(ACTION_KEYS[Action(int(action))])
        reason = end_reason(state, self.config)
        self._needs_reset = reason is not None
        reward = step_reward(state, distance_before, self.config.reward)
        self._high_score = max(self._high_score, state.score)
        if self.render_mode == "human":
            self.render()
        return (
            observe(state),
            reward,
            state.crashed,
            reason == "step_limit",
            self._info(state, reason),
        )

    @staticmethod
    def _info(state: GameState, reason: str | None) -> dict:
        return {
            "frame": state.frame,
            "score": state.score,
            "distance": state.distance,
            "end_reason": reason,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .rendering import Renderer

            self._renderer = Renderer(window=self.render_mode == "human")
        self._renderer.draw(self.simulator.state, self._high_score, debug=self.debug)
        if self.render_mode == "rgb_array":
            return self._renderer.rgb_array()
        self._renderer.present()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
