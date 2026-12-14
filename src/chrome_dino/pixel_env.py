"""Native Chrome pixels with an episode-local, fixed-stride frame history."""

import base64
import json
from collections import deque
from contextlib import contextmanager
from io import BytesIO
from time import perf_counter

import gymnasium as gym
import numpy as np

from .chromium_browser import ChromeDinoBrowser
from .chromium_env import ChromiumEnv
from .evaluation import require_build

FRAME = (50, 200)
OFFSETS = (12, 8, 4, 0)
HISTORY = max(OFFSETS) + 1
STACK = (len(OFFSETS), *FRAME)
PIXEL_VERSION = "chromium-gray-200x50-age12-8-4-0-v1"


def png_frame(data):
    from PIL import Image

    with Image.open(BytesIO(data)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint16)
    luma = rgb[..., 0] * 77 + rgb[..., 1] * 150 + rgb[..., 2] * 29
    rounded = luma.reshape(50, 3, 200, 3).sum(axis=(1, 3), dtype=np.uint32) + 1152
    return (rounded // 2304).astype(np.uint8)


def decode(frame):
    payload = base64.b64decode(frame[1:], validate=True)
    if frame[0] == "u":
        return np.frombuffer(payload, dtype=np.uint8).reshape(FRAME)
    if frame[0] != "r":
        raise ValueError("unknown native frame encoding")
    runs = np.frombuffer(payload, dtype=[("count", "<u2"), ("value", "u1")])
    return np.repeat(runs["value"], runs["count"]).reshape(FRAME)


class PixelEnv(ChromiumEnv):
    def __init__(self, *args, profile=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = gym.spaces.Box(0, 255, STACK, dtype=np.uint8)
        self.observation_version = PIXEL_VERSION
        self.history = deque(maxlen=HISTORY)
        self.latest_frame = None
        self.profile = profile
        self.timing = None

    def reset(self, **kwargs):
        self.latest_frame = None
        self.history.clear()
        return super().reset(**kwargs)

    def _advance(self, keys):
        arguments = json.dumps([keys.jump, keys.down])
        started = perf_counter() if self.profile else 0
        reply = self.backend.evaluate(
            f"chromeDinoResearch.advanceWithPixels({arguments}, {str(self.profile).lower()})"
        )
        received = perf_counter() if self.profile else 0
        self.latest_frame = decode(reply["frame"])
        if self.profile:
            self.timing = [
                *reply["times"],
                (received - started) * 1000,
                (perf_counter() - received) * 1000,
            ]
        return reply["state"]

    def _observation(self):
        if not self.history:
            self.latest_frame = decode(self.backend.evaluate("chromeDinoResearch.grayPixels()"))
            self.history.extend([self.latest_frame] * HISTORY)
        else:
            self.history.append(self.latest_frame)
        return np.stack([self.history[-age - 1] for age in OFFSETS])


@contextmanager
def locked_pixel_env(*, profile=False):
    with PixelEnv(profile=profile) as env:
        env.backend = ChromeDinoBrowser()
        require_build(env.backend.identity)
        yield env
