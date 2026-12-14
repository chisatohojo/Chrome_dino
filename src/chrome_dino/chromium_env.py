"""Gymnasium adapter for the installed Chrome Dino game."""

from io import BytesIO
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np

from .chromium_browser import FPS, ChromeDinoBrowser
from .chromium_observation import (
    OBSERVATION_HIGH,
    OBSERVATION_LOW,
    OBSERVATION_VERSION,
    observe,
)
from .config import ExperimentConfig
from .controls import ACTION_KEYS, Action
from .simulation import Keys


class ChromiumEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["rgb_array", "human"], "render_fps": FPS}

    def __init__(
        self,
        config: ExperimentConfig | None = None,
        render_mode: str | None = None,
        executable: str | Path | None = None,
        debug: bool = False,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unknown render mode {render_mode!r}")
        self.config = config if config is not None else ExperimentConfig()
        self.render_mode = render_mode
        self.executable = executable
        self.debug = debug
        self.action_space = gym.spaces.Discrete(len(Action))
        self.observation_space = gym.spaces.Box(OBSERVATION_LOW.copy(), OBSERVATION_HIGH.copy())
        self.observation_version = OBSERVATION_VERSION
        self.backend: ChromeDinoBrowser | None = None
        self.state: dict | None = None
        self.episode_seed: int | None = None
        self._needs_reset = True
        self._window = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._needs_reset = True
        self.state = None
        if self.backend is None:
            self.backend = ChromeDinoBrowser(self.executable)
        self.episode_seed = int(self.np_random.bit_generator.random_raw()) if seed is None else seed
        self.state = self.backend.reset(self.episode_seed)
        self._needs_reset = False
        if self.render_mode == "human":
            self.render()
        return self._observation(), self._info(None)

    def _observation(self):
        return observe(self.state)

    def _advance(self, keys):
        return self.backend.step(keys)

    def step(self, action: int):
        if self._needs_reset:
            raise gym.error.ResetNeeded("reset must be called before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        return self.step_keys(ACTION_KEYS[Action(int(action))])

    def step_keys(self, keys: Keys):
        """Dispatch both held keys through the native browser handlers."""
        if self._needs_reset:
            raise gym.error.ResetNeeded("reset must be called before stepping")
        if type(keys.jump) is not bool or type(keys.down) is not bool:
            raise ValueError("held keys must be booleans")
        previous_distance = self.state["distance"]
        self._needs_reset = True
        self.state = state = self._advance(keys)
        terminated = state["crashed"]
        truncated = not terminated and state["tick"] >= self.config.episode.max_steps
        self._needs_reset = terminated or truncated
        reason = "collision" if terminated else "step_limit" if truncated else None
        rewards = self.config.reward
        reward = (
            rewards.collision
            if terminated
            else (
                rewards.survival
                + rewards.distance_per_pixel * (state["distance"] - previous_distance)
            )
        )
        if self.render_mode == "human":
            self.render()
        return self._observation(), float(reward), terminated, truncated, self._info(reason)

    def _info(self, reason: str | None) -> dict:
        return {
            "frame": self.state["tick"],
            "score": self.state["score"],
            "distance": self.state["distance"],
            "end_reason": reason,
        }

    def png(self, *, debug: bool = False) -> bytes:
        if self.state is None:
            raise gym.error.ResetNeeded("reset must be called before rendering")
        return self.backend.png(debug=debug)

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        from PIL import Image

        with Image.open(BytesIO(self.png(debug=self.debug))) as image:
            rgb = np.array(image.convert("RGB"))
        if self.render_mode == "rgb_array":
            return rgb
        if self._window is None:
            from .chromium_window import ChromeDinoWindow

            self._window = ChromeDinoWindow()
        self._window.present(rgb)
        return None

    def close(self) -> None:
        if self._window is not None:
            self._window.close()
            self._window = None
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.state = None
        self._needs_reset = True
