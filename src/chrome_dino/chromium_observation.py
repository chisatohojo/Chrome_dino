"""Versioned numeric observations from the visible native game state."""

from itertools import islice

import numpy as np

from .chromium_browser import HEIGHT, WIDTH

OBSERVATION_VERSION = "chromium-visible-27-v1"
OBSERVATION_SIZE = 27
OBSERVATION_LOW = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
OBSERVATION_LOW[[2, 10, 19]] = -1.0
OBSERVATION_HIGH = np.ones(OBSERVATION_SIZE, dtype=np.float32)
KINDS = ("cactusSmall", "cactusLarge", "pterodactyl")


def observe(state: dict) -> np.ndarray:
    observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    observation[:9] = (
        state["speed"] / 14,
        state["height"] / HEIGHT,
        state["velocity"] / 16,
        state["jumping"],
        state["ducking"],
        state["diving"],
        *state["held"],
        state["reachedMin"],
    )
    runner_right = state["x"] + state["width"]
    visible = (
        item
        for item in state["obstacles"]
        if item["x"] < WIDTH and item["x"] + item["width"] > state["x"]
    )
    for slot, obstacle in enumerate(islice(visible, 2)):
        index = 9 + 9 * slot
        observation[index : index + 6] = (
            1,
            (obstacle["x"] - runner_right) / WIDTH,
            obstacle["width"] / WIDTH,
            obstacle["height"] / HEIGHT,
            obstacle["altitude"] / HEIGHT,
            (state["speed"] + obstacle["offset"]) / 14,
        )
        observation[index + 6 + KINDS.index(obstacle["kind"])] = 1
    return np.clip(observation, OBSERVATION_LOW, OBSERVATION_HIGH, out=observation)
