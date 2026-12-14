"""Image-only training adapter for the matched Double DQN runner."""

import hashlib
from functools import partial
from time import perf_counter

import numpy as np
import torch

from . import PIXEL_ENV_ID
from .chromium_observation import observe
from .cnn import ARCHITECTURE, PARAMETERS, FrameReplay, PixelQNetwork
from .dqn import DQN, Replay
from .dqn_training import ChromeBatch, digest_file, digest_state
from .evaluation import save_json
from .pixel_env import PIXEL_VERSION, STACK, locked_pixel_env


class TimedDQN(DQN):
    def __init__(self, *args, timings, **kwargs):
        self.timings = timings
        super().__init__(*args, **kwargs)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def sync_actor(self):
        start = perf_counter()
        super().sync_actor()
        self.synchronize()
        self.timings["actor_sync_ms"].append((perf_counter() - start) * 1000)

    def update(self, *args, **kwargs):
        start = perf_counter()
        result = super().update(*args, **kwargs)
        self.synchronize()
        self.timings["update_including_sync_ms"].append((perf_counter() - start) * 1000)
        return result


class PixelTraining:
    def __init__(self, path, config, seed, actor_device="cpu", *, paired=False, profile=False):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.actor_device = actor_device
        self.profile = profile
        self.replay = FrameReplay(config.capacity, config.environments, seed, path)
        self.warmup_steps = config.warmup
        self.numeric = Replay(config.warmup + 1, seed) if paired else None
        self.warm_digest = hashlib.sha256()
        self.timings = {
            "canvas_ms": [],
            "native_step_ms": [],
            "cdp_ms": [],
            "decode_ms": [],
            "actor_sync_ms": [],
            "update_including_sync_ms": [],
            "replay_sample_transfer_ms": [],
        }
        if profile:
            self.replay.profile = self.timings["replay_sample_transfer_ms"]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        try:
            save_json(self.path / "storage.json", self.replay.storage())
        finally:
            self.replay.close()

    def manifest(self):
        return {
            "environment": PIXEL_ENV_ID,
            "observation": PIXEL_VERSION,
            "architecture": ARCHITECTURE,
            "parameters": PARAMETERS,
            "shape": list(STACK),
            "actor_device": self.actor_device,
            "channels_last": True,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "allow_tf32": torch.backends.cudnn.allow_tf32,
        }

    def learner(self, config, seed, device):
        learner = TimedDQN if self.profile else DQN
        settings = {"timings": self.timings} if self.profile else {}
        return learner(
            config, seed, device, network=PixelQNetwork, actor_device=self.actor_device, **settings
        )

    def browser(self, workers):
        return ChromeBatch(workers, partial(locked_pixel_env, profile=self.profile))

    def reset(self, slot, episode, observation):
        self.replay.reset(slot, episode.index, observation[-1])

    def confirm_restored(self, slot, observation):
        np.testing.assert_array_equal(self.replay.current(slot), observation)

    def append_batch(self, step, previous, environments, actions, replies):
        for slot, (action, (pixels, reward, terminated, truncated, _)) in enumerate(
            zip(actions, replies, strict=True)
        ):
            self.replay.append(slot, pixels[-1], action, reward, terminated, truncated)
            env = environments[slot]
            if self.profile:
                for key, value in zip(
                    ("native_step_ms", "canvas_ms", "cdp_ms", "decode_ms"), env.timing, strict=True
                ):
                    self.timings[key].append(value)
            if self.numeric is not None and step + slot < self.warmup_steps:
                self.numeric.append(
                    observe(previous[slot]),
                    action,
                    reward,
                    observe(env.state),
                    terminated,
                    truncated,
                )
                self.warm_digest.update(digest_state(env.state).encode())

    def saved(self, file, step):
        receipt = {
            "file": file.relative_to(self.path).as_posix(),
            "step": step,
            "sha256": digest_file(file),
        }
        save_json(self.path / "receipts" / f"{file.stem}.json", receipt)
        save_json(self.path / "latest.json", receipt)


def numeric_warmup(reference, seeds, workers):
    """Replay the archived warm-up inputs without evaluating a numeric policy."""
    digest = hashlib.sha256()
    actions = reference["arrays"]["actions"][:10_000].numpy()
    with ChromeBatch(workers) as browser:
        next_seed = workers
        for env, seed in zip(browser.envs, seeds[:workers], strict=True):
            env.reset(seed=seed)
        for offset in range(0, len(actions), workers):
            replies = browser.step(actions[offset : offset + workers])
            for i, (_, reward, terminated, truncated, _) in enumerate(replies):
                tick = offset + i
                if (
                    reward != float(reference["arrays"]["rewards"][tick])
                    and np.float32(reward) != reference["arrays"]["rewards"][tick].item()
                ) or (terminated, truncated) != (
                    bool(reference["arrays"]["terminated"][tick]),
                    bool(reference["arrays"]["truncated"][tick]),
                ):
                    raise ValueError("numeric warm-up state no longer matches the control")
                env = browser.envs[i]
                digest.update(digest_state(env.state).encode())
                if terminated or truncated:
                    env.reset(seed=seeds[next_seed])
                    next_seed += 1
    return digest.hexdigest()
