"""Collect from isolated Chrome instances, update DQN, and save resumable state."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import groupby
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
import torch

from . import CHROMIUM_ENV_ID, CHROMIUM_ENV_VERSION
from .action_hold import ActionHold, Decision, start_probability
from .chromium_observation import OBSERVATION_VERSION
from .config import ExperimentConfig
from .dqn import DQN, EXPLORATION_DEFAULTS, REPLAY_DEFAULTS, DQNConfig, Replay, choose
from .evaluation import EXPECTED_BUILD, locked_env, save_json
from .prioritized_replay import PrioritizedReplay, sampled_details, tree_summary

MILESTONES = (0, 10_000, 25_000, 50_000, 100_000, *range(200_000, 1_000_001, 100_000))


def digest_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_state(state) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def normalized_manifest(manifest):
    if "dqn" not in manifest:
        return manifest
    return {
        **manifest,
        "dqn": {"algorithm": "dqn", **EXPLORATION_DEFAULTS, **REPLAY_DEFAULTS, **manifest["dqn"]},
    }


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

    def __init__(self, n: int, environment=locked_env):
        self.n = n
        self.environment = environment
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.envs = [self.stack.enter_context(self.environment()) for _ in range(self.n)]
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


def key_holds(actions):
    result = {"jump": {}, "duck": {}}
    for action, group in groupby(actions):
        if action:
            bins = result[("jump", "duck")[action - 1]]
            length = str(sum(1 for _ in group))
            bins[length] = bins.get(length, 0) + 1
    return result


class ExplorationWindow:
    """Statistics for one saved interval across all Chrome slots."""

    def __init__(self, start):
        self.row = {
            "kind": "exploration",
            "start": start,
            "starts": 0,
            "held": 0,
            "greedy": 0,
            "epsilon_sum": 0.0,
            "probability_sum": 0.0,
            "eligible": 0,
            "drawn": {},
            "realized": {},
            "warm_speed": [0, 0, 0, 0],
        }

    def observe(self, decision, epsilon, p, speed, *, warm, realized):
        row = self.row
        row["epsilon_sum"] += epsilon
        if decision.source != "hold":
            row["eligible"] += 1
            row["probability_sum"] += p
        row[{"start": "starts", "hold": "held", "greedy": "greedy"}[decision.source]] += 1
        for value, name in ((decision.drawn, "drawn"), (realized, "realized")):
            if value:
                key = str(value)
                row[name][key] = row[name].get(key, 0) + 1
        if warm:
            row["warm_speed"][(speed >= 7) + (speed >= 8.5) + (speed >= 13)] += 1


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
    telemetry=False,
    warmup_check=None,
    detailed_diagnostics=False,
    variant=None,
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
    if variant is not None:
        manifest.update(variant.manifest())
    metadata = path / "manifest.json"
    if metadata.exists():
        recorded = json.loads(metadata.read_text(encoding="utf-8"))
        if normalized_manifest(recorded) != manifest or resume is None:
            raise ValueError("use the same configuration and an explicit resume checkpoint")
    else:
        if resume is not None:
            raise ValueError("resume in the original experiment directory")
        save_json(metadata, manifest)

    learner = (
        DQN(config, seed_spec["initialization"], device)
        if variant is None
        else variant.learner(config, seed_spec["initialization"], device)
    )
    prioritized = config.replay_mode == "prioritized"
    replay = (
        variant.replay
        if variant is not None
        else (
            PrioritizedReplay(
                config.capacity,
                seed_spec["sampling"],
                config.priority_alpha,
                config.priority_epsilon,
            )
            if prioritized
            else Replay(config.capacity, seed_spec["sampling"])
        )
    )
    exploration = np.random.default_rng(seed_spec["exploration"])
    hold = (
        ActionHold(
            config.environments,
            config.hold_min,
            config.hold_max,
            exploration,
            np.random.default_rng(seed_spec["hold"]),
        )
        if config.exploration_mode == "action_hold"
        else None
    )
    seeds = seed_spec["environment"]
    state = (
        torch.load(resume, map_location="cpu", weights_only=True, mmap=variant is not None)
        if resume
        else None
    )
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
        if prioritized and state["priority_beta_next"] != config.beta(learner.updates):
            raise ValueError("priority beta schedule differs from checkpoint")
        if learner.actor is not learner.online:
            learner.actor.load_state_dict(state["actor"])
        replay.restore(state["replay"])
        exploration.bit_generator.state = state["exploration_rng"]
        if hold is not None:
            hold.restore(state["action_hold"])
        torch.set_rng_state(state["torch_rng"])
        if learner.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        steps, next_seed, total_wall = state["step"], state["next_seed"], state["seconds"]
    window = ExplorationWindow(steps) if telemetry else None

    def new_episode(env):
        nonlocal next_seed
        if next_seed >= len(seeds):
            raise RuntimeError("training environment seed reservation exhausted")
        episode = Episode(seeds[next_seed], next_seed)
        next_seed += 1
        return episode, env.reset(seed=episode.seed)[0]

    started = perf_counter()
    with (
        (
            ChromeBatch(config.environments)
            if variant is None
            else variant.browser(config.environments)
        ) as browser,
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
            if variant is not None:
                if state is None:
                    variant.reset(i, episode, obs)
                else:
                    variant.confirm_restored(i, obs)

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
            saved = save_immutable(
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
                    **({"priority_beta_next": config.beta(learner.updates)} if prioritized else {}),
                    "torch_rng": torch.get_rng_state(),
                    "exploration_rng": exploration.bit_generator.state,
                    **({"action_hold": hold.snapshot()} if hold is not None else {}),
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
            if variant is not None:
                variant.saved(saved, steps)
            return saved

        if steps == 0:
            light()
            if variant is not None and state is None:
                full()
        boundaries = iter(
            sorted(
                {
                    budget,
                    *range(full_every, budget + 1, full_every),
                    *light_steps,
                    *([config.warmup] if telemetry else []),
                }
            )
        )
        upcoming = next(s for s in boundaries if s > steps)
        grad_updates = grad_clipped = 0

        def observe_gradient(norm):
            nonlocal grad_updates, grad_clipped
            grad_updates += 1
            grad_clipped += norm > config.clip_norm

        gradient_callback = observe_gradient if detailed_diagnostics else None
        while steps < budget:
            count = min(config.environments, upcoming - steps)
            eps = config.epsilon(steps)
            batch_obs = np.stack(observations[:count])
            if hold is None:
                actions, explored = choose(
                    learner.actor, batch_obs, eps, exploration, device=learner.actor_device
                )
                decisions = (
                    [
                        Decision(int(action), "start" if pick else "greedy", 0, int(pick))
                        for action, pick in zip(actions, explored, strict=True)
                    ]
                    if telemetry
                    else ()
                )
                p = eps
            else:

                def greedy(indices, batch_obs=batch_obs):
                    with torch.inference_mode():
                        return (
                            learner.actor(
                                torch.from_numpy(batch_obs[indices]).to(learner.actor_device)
                            )
                            .argmax(1)
                            .tolist()
                        )

                decisions = hold.decide(count, eps, greedy)
                actions = [d.action for d in decisions]
                explored = [d.source != "greedy" for d in decisions]
                p = start_probability(eps, config.hold_min, config.hold_max)
            previous = [env.state for env in browser.envs[:count]]
            replies = browser.step(actions)
            if variant is None:
                append_transitions(replay, observations[:count], actions, replies)
            else:
                variant.append_batch(steps, previous, browser.envs, actions, replies)
            for i, (reply, action, random_pick) in enumerate(zip(replies, actions, explored)):
                obs, reward, terminated, truncated, info = reply
                env = browser.envs[i]
                steps += 1
                episodes[i].step(action, random_pick, reward, previous[i], env.state)
                observations[i] = obs
                ended = terminated or truncated
                if window is not None:
                    decision = decisions[i]
                    realized = 0
                    if random_pick and (not decision.remaining or ended):
                        realized = hold.requested[i] - decision.remaining if hold is not None else 1
                    window.observe(
                        decision,
                        eps,
                        p,
                        previous[i]["speed"],
                        warm=steps <= config.warmup,
                        realized=realized,
                    )
                if ended:
                    extras = (
                        {"key_holds": key_holds(episodes[i].actions)}
                        if telemetry and steps <= config.warmup
                        else {}
                    )
                    write_event(
                        events,
                        {
                            "kind": "episode",
                            **episodes[i].report(steps, info["end_reason"]),
                            **extras,
                        },
                    )
                    if hold is not None:
                        hold.reset(i)
                    episodes[i], observations[i] = new_episode(env)
                    if variant is not None:
                        variant.reset(i, episodes[i], observations[i])
                if (
                    steps > config.warmup
                    and steps % config.update_every == 0
                    and replay.size >= config.batch
                ):
                    measure = learner.updates == 0 or (learner.updates + 1) % 250 == 0
                    details = {}
                    if prioritized:
                        beta = config.beta(learner.updates)
                        draw = replay.sample(config.batch, learner.device, beta=beta)
                        if measure:
                            details["priority_sample"] = sampled_details(replay, draw, beta)
                        metrics = learner.update(
                            draw.batch,
                            measure=measure,
                            observe_gradient=gradient_callback,
                            importance=draw.weights,
                            update_priorities=partial(replay.update_priorities, draw.indices),
                        )
                    else:
                        metrics = learner.update(
                            replay.sample(config.batch, learner.device),
                            measure=measure,
                            observe_gradient=gradient_callback,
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
                                **details,
                            },
                        )
            if steps == upcoming:
                if detailed_diagnostics:
                    write_event(
                        events,
                        {
                            "kind": "gradients",
                            "step": steps,
                            "updates": grad_updates,
                            "clipped": grad_clipped,
                        },
                    )
                    grad_updates = grad_clipped = 0
                if window is not None:
                    write_event(events, {**window.row, "step": steps})
                    window = ExplorationWindow(steps)
                    if steps == config.warmup:
                        write_event(
                            events,
                            {
                                "kind": "warmup_active",
                                "step": steps,
                                "episodes": [
                                    {
                                        "steps": len(ep.actions),
                                        "passed": ep.passed,
                                        "dives": ep.dives,
                                        "key_holds": key_holds(ep.actions),
                                    }
                                    for ep in episodes
                                ],
                            },
                        )
                if steps == config.warmup and warmup_check is not None:
                    events.flush()
                    warmup_check(replay, learner)
                if prioritized:
                    write_event(
                        events,
                        {"kind": "priority_population", "step": steps, **tree_summary(replay)},
                    )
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
