"""Collect from isolated Chrome instances, update DQN, and save resumable state."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
import torch

from . import CHROMIUM_ENV_ID, CHROMIUM_ENV_VERSION
from .chromium_observation import OBSERVATION_VERSION
from .config import ExperimentConfig
from .dqn import DQN, DQNConfig, Replay, choose
from .evaluation import EXPECTED_BUILD, locked_env, save_json

MILESTONES = (0, 10_000, 25_000, 50_000, 100_000, *range(200_000, 1_000_001, 100_000))


def digest_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_state(state) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def normalized_manifest(manifest):
    if "dqn" not in manifest:
        return manifest
    return {**manifest, "dqn": {"algorithm": "dqn", **manifest["dqn"]}}


def save_immutable(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path = path.with_name(f"{path.stem}-retry-{time_ns()}{path.suffix}")
    temporary = path.with_name(f".{path.name}.{time_ns()}.incomplete")
    try:
        with temporary.open("xb") as file:
            torch.save(data, file)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class ChromeBatch:
    """No autoreset; the terminal observation remains valid until explicitly reset."""

    def __init__(self, n: int):
        self.n = n
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.envs = [self.stack.enter_context(locked_env()) for _ in range(self.n)]
            self.pool = self.stack.enter_context(ThreadPoolExecutor(self.n))
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        self.stack.close()

    def step(self, actions):
        futures = [
            self.pool.submit(env.step, int(action)) for env, action in zip(self.envs, actions)
        ]
        return [future.result() for future in futures]


def append_transitions(replay, observations, actions, replies):
    """Copy the final observations before a caller resets any finished slot."""
    for obs, action, (next_obs, reward, terminated, truncated, _) in zip(
        observations, actions, replies, strict=True
    ):
        replay.append(obs, action, reward, next_obs, terminated, truncated)


@dataclass
class Episode:
    seed: int
    index: int
    actions: list[int] = field(default_factory=list)
    selections: list[int] = field(default_factory=lambda: [0, 0, 0])
    exploration: int = 0
    passed: int = 0
    score: int = 0
    reward: float = 0.0
    jumps: int = 0
    ducks: int = 0
    dives: int = 0
    holding: int = 0
    hold_lengths: dict = field(default_factory=dict)
    release_heights: dict = field(default_factory=dict)
    bird: bool = False
    max_speed: bool = False

    def step(self, action, exploratory, reward, previous, state):
        action = int(action)
        self.actions.append(action)
        self.selections[action] += 1
        self.exploration += bool(exploratory)
        self.score = state["score"]
        self.reward += reward
        self.jumps += state["jumping"] and not previous["jumping"]
        self.ducks += state["ducking"] and not previous["ducking"]
        self.dives += state["diving"] and not previous["diving"]
        self.max_speed |= state["speed"] >= 13
        self.bird |= state["speed"] >= 8.5
        if action == 1:
            self.holding += 1
        elif self.holding:
            bucket = int(previous["height"] // 10) * 10
            self.release_heights[bucket] = self.release_heights.get(bucket, 0) + 1
            self.finish_hold()
        old, new = previous["obstacles"], state["obstacles"]
        if new and (not old or new[-1]["x"] > old[-1]["x"]):
            new = new[:-1]
        for before, after in zip(reversed(old), reversed(new)):
            self.passed += before["x"] + before["width"] > state["x"] >= after["x"] + after["width"]

    def finish_hold(self):
        if self.holding:
            self.hold_lengths[self.holding] = self.hold_lengths.get(self.holding, 0) + 1
            self.holding = 0

    def report(self, step, reason):
        self.finish_hold()
        row = asdict(self)
        row["episode_steps"] = len(row.pop("actions"))
        row["step"] = step
        row["reason"] = reason
        return row


def write_event(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")


def train(
    path: Path,
    name: str,
    seed_spec: dict,
    config: DQNConfig,
    budget: int,
    *,
    device: str = "cpu",
    resume: Path | None = None,
    light_steps=MILESTONES,
    full_every=100_000,
):
    if budget < 1 or full_every < 1:
        raise ValueError("positive training budget and checkpoint interval required")
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "experiment": name,
        "dqn": asdict(config),
        "device": device,
        "torch": str(torch.__version__),
        "browser": EXPECTED_BUILD,
        "environment": CHROMIUM_ENV_ID,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation": OBSERVATION_VERSION,
        "settings": asdict(ExperimentConfig()),
        "seeds_sha256": digest_state(seed_spec),
    }
    metadata = path / "manifest.json"
    if metadata.exists():
        recorded = json.loads(metadata.read_text(encoding="utf-8"))
        if normalized_manifest(recorded) != manifest or resume is None:
            raise ValueError("use the same configuration and an explicit resume checkpoint")
    else:
        if resume is not None:
            raise ValueError("resume in the original experiment directory")
        save_json(metadata, manifest)

    learner = DQN(config, seed_spec["initialization"], device)
    replay = Replay(config.capacity, seed_spec["sampling"])
    exploration = np.random.default_rng(seed_spec["exploration"])
    seeds = seed_spec["environment"]
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    steps = next_seed = 0
    total_wall = 0.0
    if state is not None:
        if normalized_manifest(state["manifest"]) != manifest or state["step"] >= budget:
            raise ValueError("checkpoint manifest differs or target is already reached")
        if seeds[: state["next_seed"]] != state["reserved_seeds"]:
            raise ValueError("checkpoint seed reservations differ")
        learner.online.load_state_dict(state["online"])
        learner.target.load_state_dict(state["target"])
        learner.optimizer.load_state_dict(state["optimizer"])
        learner.updates = state["updates"]
        if learner.actor is not learner.online:
            learner.actor.load_state_dict(state["actor"])
        replay.restore(state["replay"])
        exploration.bit_generator.state = state["exploration_rng"]
        torch.set_rng_state(state["torch_rng"])
        if learner.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        steps, next_seed, total_wall = state["step"], state["next_seed"], state["seconds"]

    def new_episode(env):
        nonlocal next_seed
        if next_seed >= len(seeds):
            raise RuntimeError("training environment seed reservation exhausted")
        episode = Episode(seeds[next_seed], next_seed)
        next_seed += 1
        return episode, env.reset(seed=episode.seed)[0]

    started = perf_counter()
    with (
        ChromeBatch(config.environments) as browser,
        (path / f"events-{steps:07d}-{time_ns()}.jsonl").open(
            "x", encoding="utf-8", buffering=1
        ) as events,
    ):
        episodes, observations = [], []
        for i, env in enumerate(browser.envs):
            if state is None:
                episode, obs = new_episode(env)
            else:
                episode = Episode(**state["episodes"][i])
                obs, _ = env.reset(seed=episode.seed)
                for action in episode.actions:
                    obs, _, term, trunc, _ = env.step(action)
                    if term or trunc:
                        raise ValueError("active checkpoint episode terminated during restoration")
                if digest_state(env.state) != state["states"][i]:
                    raise ValueError("active Chrome state differs from checkpoint")
            episodes.append(episode)
            observations.append(obs)

        def light():
            return save_immutable(
                path / "weights" / f"{steps:07d}.pt",
                {
                    "manifest": manifest,
                    "step": steps,
                    "updates": learner.updates,
                    "online": learner.online.state_dict(),
                },
            )

        def full():
            return save_immutable(
                path / "full" / f"{steps:07d}.pt",
                {
                    "manifest": manifest,
                    "step": steps,
                    "updates": learner.updates,
                    "epsilon": config.epsilon(steps),
                    "online": learner.online.state_dict(),
                    "target": learner.target.state_dict(),
                    "optimizer": learner.optimizer.state_dict(),
                    "actor": learner.actor.state_dict(),
                    "replay": replay.snapshot(),
                    "torch_rng": torch.get_rng_state(),
                    "exploration_rng": exploration.bit_generator.state,
                    "cuda_rng": torch.cuda.get_rng_state_all()
                    if learner.device.type == "cuda"
                    else [],
                    "next_seed": next_seed,
                    "reserved_seeds": seeds[:next_seed],
                    "episodes": [asdict(ep) for ep in episodes],
                    "states": [digest_state(env.state) for env in browser.envs],
                    "seconds": total_wall + perf_counter() - started,
                },
            )

        if steps == 0:
            light()
        boundaries = iter(
            sorted({budget, *range(full_every, budget + 1, full_every), *light_steps})
        )
        upcoming = next(s for s in boundaries if s > steps)
        while steps < budget:
            count = min(config.environments, upcoming - steps)
            eps = config.epsilon(steps)
            actions, explored = choose(
                learner.actor, np.stack(observations[:count]), eps, exploration
            )
            previous = [env.state for env in browser.envs[:count]]
            replies = browser.step(actions)
            append_transitions(replay, observations[:count], actions, replies)
            for i, (reply, action, random_pick) in enumerate(zip(replies, actions, explored)):
                obs, reward, terminated, truncated, info = reply
                env = browser.envs[i]
                steps += 1
                episodes[i].step(action, random_pick, reward, previous[i], env.state)
                observations[i] = obs
                if terminated or truncated:
                    write_event(
                        events, {"kind": "episode", **episodes[i].report(steps, info["end_reason"])}
                    )
                    episodes[i], observations[i] = new_episode(env)
                if (
                    steps > config.warmup
                    and steps % config.update_every == 0
                    and replay.size >= config.batch
                ):
                    metrics = learner.update(
                        replay.sample(config.batch, learner.device),
                        measure=learner.updates == 0 or (learner.updates + 1) % 250 == 0,
                    )
                    if metrics is not None:
                        write_event(
                            events,
                            {
                                "kind": "update",
                                "step": steps,
                                "updates": learner.updates,
                                "epsilon": config.epsilon(steps),
                                **metrics,
                            },
                        )
            if steps == upcoming:
                wall = total_wall + perf_counter() - started
                latest = light() if steps in light_steps or steps == budget else None
                checkpoint = full() if steps % full_every == 0 or steps == budget else None
                row = {
                    "kind": "progress",
                    "step": steps,
                    "updates": learner.updates,
                    "epsilon": config.epsilon(steps),
                    "seconds": wall,
                    "weights": latest.name if latest else None,
                    "full": checkpoint.name if checkpoint else None,
                }
                write_event(events, row)
                print(json.dumps({"experiment": name, **row}), flush=True)
                if steps < budget:
                    upcoming = next(boundaries)
        # Keep the completed run's head checkpoint discoverable without rewriting older results.
        with (
            suppress(FileExistsError),
            (path / f"complete-{budget:07d}.json").open("x", encoding="utf-8") as done,
        ):
            json.dump(row, done)
        return row
