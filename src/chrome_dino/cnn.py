"""Double-DQN image policy and a frame-deduplicated transition ring."""

from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .dqn import Batch
from .pixel_env import FRAME, HISTORY, OFFSETS

PARAMETERS = 251_283
ARCHITECTURE = "conv-16x5-32x3-32x3-fc64-ddqn-v1"


class PixelQNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 16, 5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2)
        self.hidden = nn.Linear(3680, 64)
        self.output = nn.Linear(64, 3)
        self.to(memory_format=torch.channels_last)

    def activations(self, pixels):
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[1:] != (4, *FRAME):
            raise ValueError("CNN input must be uint8 image stacks shaped N×4×50×200")
        image = pixels.to(dtype=torch.float32, memory_format=torch.channels_last).mul_(1 / 255)
        first = self.conv1(image).relu()
        second = self.conv2(first).relu()
        third = self.conv3(second).relu()
        hidden = self.hidden(third.flatten(1)).relu()
        return first, second, third, hidden, self.output(hidden)

    def forward(self, pixels):
        return self.activations(pixels)[-1]


class FrameReplay:
    """Each transition owns its new frame; evicted frames live until their last reference."""

    def __init__(self, capacity, slots, seed, directory=None):
        if capacity < 1 or slots < 1:
            raise ValueError("positive replay capacity and slot count required")
        self.capacity, self.slots = capacity, slots
        self.rng = np.random.default_rng(seed)
        self.temp = TemporaryDirectory(prefix="ring-", dir=directory) if directory else None
        shape = (capacity, *FRAME)
        self.frames = (
            np.memmap(Path(self.temp.name) / "frames.u8", dtype=np.uint8, mode="w+", shape=shape)
            if self.temp
            else np.empty(shape, dtype=np.uint8)
        )
        self.arrays = {
            "actions": np.empty(capacity, np.int64),
            "rewards": np.empty(capacity, np.float32),
            "terminated": np.empty(capacity, np.bool_),
            "truncated": np.empty(capacity, np.bool_),
            "episodes": np.empty(capacity, np.int64),
            "slots": np.empty(capacity, np.uint8),
        }
        self.ids = np.empty((capacity, 2, len(OFFSETS)), dtype=np.int64)
        self.live = [deque(maxlen=HISTORY) for _ in range(slots)]
        self.episodes = [None] * slots
        self.ended = [True] * slots
        self.references = Counter()
        self.extra = {}
        self.total = 0
        self.profile = None

    @property
    def size(self):
        return min(self.total, self.capacity)

    @property
    def cursor(self):
        return self.total % self.capacity

    def close(self):
        if self.temp:
            self.frames._mmap.close()
            self.temp.cleanup()
            self.temp = None

    def _release(self, frame):
        self.references[frame] -= 1
        if self.references[frame] == 0:
            del self.references[frame]
            self.extra.pop(frame, None)

    def reset(self, slot, episode, frame):
        if not self.ended[slot]:
            raise ValueError("cannot replace an active replay episode")
        for old in self.live[slot]:
            self._release(old)
        initial = -episode - 1
        if initial in self.extra:
            raise ValueError("episode IDs must be unique")
        self.extra[initial] = frame.copy()
        self.live[slot] = deque([initial] * HISTORY, maxlen=HISTORY)
        self.references[initial] = HISTORY
        self.episodes[slot] = episode
        self.ended[slot] = False

    def append(self, slot, frame, action, reward, terminated, truncated):
        if self.ended[slot] or not self.live[slot]:
            raise ValueError("initialize the episode before recording a transition")
        if frame.shape != FRAME or frame.dtype != np.uint8 or not np.isfinite(reward):
            raise ValueError("invalid image replay transition")
        history = self.live[slot]
        current = [history[-age - 1] for age in OFFSETS]
        upcoming = [history[-age] if age else self.total for age in OFFSETS]
        self.references.update(current)
        self.references.update(upcoming)
        self.references[self.total] += 1
        if self.total >= self.capacity:
            for ident in self.ids[self.cursor].flat:
                self._release(int(ident))
            evicted = self.total - self.capacity
            if evicted in self.references:
                self.extra[evicted] = self.frames[self.cursor].copy()
        self.frames[self.cursor] = frame
        self.ids[self.cursor] = (current, upcoming)
        values = action, reward, terminated, truncated, self.episodes[slot], slot
        for array, value in zip(self.arrays.values(), values, strict=True):
            array[self.cursor] = value
        self._release(history[0])
        history.append(self.total)
        self.total += 1
        self.ended[slot] = terminated or truncated

    def images(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        # Advanced indexing makes an independent batch before the frame ring may advance.
        output = self.frames[ids % self.capacity]
        for index in np.argwhere(ids < self.total - self.size):
            position = tuple(index)
            output[position] = self.extra[int(ids[position])]
        return output

    def current(self, slot):
        history = self.live[slot]
        return self.images([history[-age - 1] for age in OFFSETS])

    def sample(self, count, device="cpu"):
        start = perf_counter() if self.profile is not None else 0
        if not 1 <= count <= self.size:
            raise ValueError("batch exceeds available image replay")
        indices = self.rng.integers(self.size, size=count)
        images = self.images(self.ids[indices])
        data = [
            torch.from_numpy(x)
            for x in (
                images[:, 0],
                self.arrays["actions"][indices],
                self.arrays["rewards"][indices],
                images[:, 1],
                self.arrays["terminated"][indices],
                self.arrays["truncated"][indices],
            )
        ]
        gathered = perf_counter() if self.profile is not None else 0
        batch = Batch(*(item.to(device) for item in data))
        if self.profile is not None:
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize()
            self.profile.append(((gathered - start) * 1000, (perf_counter() - gathered) * 1000))
        return batch

    def snapshot(self):
        return {
            "format": "pixel-frame-ring-v1",
            "capacity": self.capacity,
            "slots": self.slots,
            "total": self.total,
            "rng": self.rng.bit_generator.state,
            "frames": torch.from_numpy(self.frames[: self.size]),
            "ids": torch.from_numpy(self.ids[: self.size]),
            "arrays": {
                key: torch.from_numpy(array[: self.size]) for key, array in self.arrays.items()
            },
            "extra": {key: torch.from_numpy(value) for key, value in self.extra.items()},
            "live": [list(history) for history in self.live],
            "episodes": self.episodes.copy(),
            "ended": self.ended.copy(),
        }

    def restore(self, state):
        if (state["format"], state["capacity"], state["slots"]) != (
            "pixel-frame-ring-v1",
            self.capacity,
            self.slots,
        ):
            raise ValueError("image replay configuration differs from checkpoint")
        self.total = state["total"]
        self.rng.bit_generator.state = state["rng"]
        self.frames[: self.size] = state["frames"].numpy()
        self.ids[: self.size] = state["ids"].numpy()
        for key, array in self.arrays.items():
            array[: self.size] = state["arrays"][key].numpy()
        self.extra = {key: value.numpy().copy() for key, value in state["extra"].items()}
        self.live = [deque(history, maxlen=HISTORY) for history in state["live"]]
        self.episodes = state["episodes"].copy()
        self.ended = state["ended"].copy()
        keys, counts = np.unique(self.ids[: self.size], return_counts=True)
        self.references = Counter(dict(zip(keys.tolist(), counts.tolist(), strict=True)))
        for history in self.live:
            self.references.update(history)

    def storage(self):
        return {
            "capacity_frame_bytes": self.frames.nbytes,
            "stored_frame_bytes": self.size * int(np.prod(FRAME)),
            "retained_frames": len(self.extra),
            "retained_bytes": sum(frame.nbytes for frame in self.extra.values()),
            "index_and_scalar_bytes": self.ids.nbytes + sum(a.nbytes for a in self.arrays.values()),
        }
