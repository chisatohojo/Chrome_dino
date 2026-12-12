"""Build-locked evaluation with durable episode records."""

import hashlib
import json
import os
import subprocess
import tomllib
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from tempfile import NamedTemporaryFile
from time import perf_counter

from . import CHROMIUM_ENV_ID, CHROMIUM_ENV_VERSION
from .agents import AGENTS
from .chromium_browser import FPS, ChromeDinoBrowser, chrome_seed
from .chromium_env import ChromiumEnv
from .chromium_observation import KINDS, OBSERVATION_VERSION
from .config import ExperimentConfig
from .controls import ACTION_KEYS
from .evaluation_seeds import derive, phase1_seeds

EXPECTED_BUILD = {
    "product": "Chrome/158.0.8127.108",
    "revision": "@5ff9b21a37fbc784561076fb23670ae4694bb605",
}


def require_build(identity: dict, allow_unvalidated: bool = False) -> str:
    if identity == EXPECTED_BUILD:
        return "pinned"
    if not allow_unvalidated:
        raise ValueError(f"Unvalidated Chrome build {identity!r}; expected {EXPECTED_BUILD!r}")
    return "unvalidated"


@contextmanager
def locked_env(allow_unvalidated=False, expected=None):
    with ChromiumEnv() as env:
        env.backend = ChromeDinoBrowser()
        require_build(env.backend.identity, allow_unvalidated)
        if expected is not None and expected != env.backend.identity:
            raise ValueError("Chrome build changed within this experiment")
        yield env


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, data) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def manifest(root: Path, config: Path, seeds: Path, allow_unvalidated: bool) -> dict:
    settings = tomllib.loads(config.read_text(encoding="utf-8"))["agents"]
    if set(settings) != set(AGENTS):
        raise ValueError("configure exactly the five Phase 1 agents")
    public = json.loads(seeds.read_text(encoding="utf-8"))
    if public["phase1"] != phase1_seeds() or public["final_count"] != 128:
        raise ValueError("invalid Phase 1 seed manifest")
    with locked_env(allow_unvalidated) as env:
        identity = env.backend.identity
    package = Path(__file__).parent
    source = hashlib.sha256()
    for path in sorted(p for p in package.iterdir() if p.suffix in (".py", ".js")):
        source.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    data = {
        "experiment_id": root.name,
        "schema_version": 1,
        "source_sha256": source.hexdigest(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "environment_id": CHROMIUM_ENV_ID,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "observation": "float32[27]",
        "actions": 3,
        "fps": FPS,
        "browser": identity,
        "build_condition": require_build(identity, allow_unvalidated),
        "settings": asdict(ExperimentConfig()),
        "seed_manifest": public,
        "agents": {name: AGENTS[name](**settings[name]).spec() for name in AGENTS},
    }
    path = root / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if {**data, "git_commit": previous["git_commit"]} != previous:
            raise ValueError("experiment manifest differs; use a new experiment directory")
        return previous
    save_json(path, data)
    return data


def episode_path(root: Path, split: str, name: str, index: int) -> Path:
    return root / split / "episodes" / name / f"{index:03}.json"


def run_episode(env, meta, split, name, index, seed, *, capture=None, initial=None) -> dict:
    agent = AGENTS[name](**meta["agents"][name]["config"])
    seed_agent = derive(f"agent/{split}/{name}", index)
    agent.reset(seed_agent)
    started = perf_counter()
    obs = env.reset(seed=seed)[0] if initial is None else initial
    actions = [0, 0, 0]
    inputs = bytearray()
    course = []
    last_rightmost = -1
    jumps = ducks = 0
    reward_total = 0.0
    reached_maximum = False
    stepping = env.step if capture is None else lambda action: capture(ACTION_KEYS[action])
    while True:
        action = agent.act(obs)
        old_airborne, old_duck = bool(obs[3]), bool(obs[4])
        obs, reward, terminated, truncated, info = stepping(action)
        actions[int(action)] += 1
        inputs.append(int(action))
        jumps += bool(obs[3]) and not old_airborne
        ducks += bool(obs[4]) and not old_duck
        reward_total += reward
        state = env.state
        reached_maximum |= state["speed"] >= 13.0
        if state["obstacles"]:
            newest = state["obstacles"][-1]
            # The native constructor starts beyond the canvas by a type-specific offset.
            if newest["x"] >= 600 and newest["x"] > last_rightmost:
                course.append(
                    [
                        state["tick"],
                        newest["kind"],
                        newest["width"],
                        newest["height"],
                        newest["altitude"],
                        newest["offset"],
                    ]
                )
            last_rightmost = newest["x"]
        else:
            last_rightmost = -1
        if terminated or truncated:
            break
    candidates = state["obstacles"]
    collision = (
        candidates[0]["kind"] if terminated and candidates else "unknown" if terminated else None
    )
    elapsed = perf_counter() - started
    return {
        "schema_version": 1,
        "experiment_id": meta["experiment_id"],
        "git_commit": meta["git_commit"],
        "source_sha256": meta["source_sha256"],
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "browser": meta["browser"],
        "settings": meta["settings"],
        "agent": agent.spec(),
        "split": split,
        "episode": index,
        "environment_seed": seed,
        "chrome_seed": chrome_seed(seed),
        "agent_seed": seed_agent,
        "steps": info["frame"],
        "score": info["score"],
        "reward": reward_total,
        "reason": info["end_reason"],
        "seconds": elapsed,
        "reached_maximum_speed": reached_maximum,
        "collision_estimate": collision,
        "action_counts": actions,
        "jumps": jumps,
        "ducks": ducks,
        "inputs_sha256": hashlib.sha256(inputs).hexdigest(),
        "course_entries": course,
    }


def _worker(root, meta, split, jobs):
    with locked_env(meta["build_condition"] == "unvalidated", meta["browser"]) as env:
        for name, index, seed in jobs:
            row = run_episode(env, meta, split, name, index, seed)
            save_json(episode_path(root, split, name, index), row)


def evaluate(root: Path, meta: dict, split: str, workers: int = 1) -> list[dict]:
    if split not in phase1_seeds():
        raise ValueError("Phase 1 can only run development or validation")
    frozen = root / "frozen.json"
    if split == "validation" and (not frozen.is_file() or json.loads(frozen.read_text()) != meta):
        raise ValueError("freeze the completed development experiment before validation")
    jobs = [
        (name, index, seed)
        for index, seed in enumerate(phase1_seeds()[split])
        for name in AGENTS
        if not episode_path(root, split, name, index).exists()
    ]
    if jobs:
        groups = min(len(jobs), workers)
        if groups == 1:
            _worker(root, meta, split, jobs)
        else:
            with ProcessPoolExecutor(groups, mp_context=get_context("spawn")) as pool:
                futures = [
                    pool.submit(_worker, root, meta, split, jobs[i::groups]) for i in range(groups)
                ]
                for future in futures:
                    future.result()
    return read_episodes(root, split)


def read_episodes(root: Path, split: str) -> list[dict]:
    return [
        json.loads(episode_path(root, split, name, i).read_text(encoding="utf-8"))
        for name in AGENTS
        for i in range(len(phase1_seeds()[split]))
    ]


def aggregate(rows) -> dict:
    scores = [row["score"] for row in rows]
    q1, _, q3 = quantiles(scores, n=4, method="inclusive") if len(scores) > 1 else scores * 3
    steps = sum(row["steps"] for row in rows)
    wall = sum(row["seconds"] for row in rows)
    total = len(rows)
    return {
        "episodes": total,
        "mean": mean(scores),
        "median": median(scores),
        "std": stdev(scores) if total > 1 else 0,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": min(scores),
        "max": max(scores),
        "mean_steps": steps / total,
        "mean_survival_s": steps / total / FPS,
        "mean_reward": mean(row["reward"] for row in rows),
        "maximum_speed_rate": mean(row["reached_maximum_speed"] for row in rows),
        "limit_rate": mean(row["reason"] == "step_limit" for row in rows),
        "collisions": {
            kind: sum(row["collision_estimate"] == kind for row in rows)
            for kind in (*KINDS, "unknown")
        },
        "action_ratios": [sum(row["action_counts"][i] for row in rows) / steps for i in range(3)],
        "jumps": sum(row["jumps"] for row in rows),
        "ducks": sum(row["ducks"] for row in rows),
        "episode_seconds_sum": wall,
        "steps_per_episode_second": steps / wall,
    }


def representatives(rows):
    ordered = sorted(rows, key=lambda row: (row["score"], row["episode"], row["agent"]["id"]))
    failures = [row for row in ordered if row["reason"] == "collision"]
    distinctive = [
        row for row in failures if row["collision_estimate"] == "pterodactyl"
    ] or failures
    limited = [row for row in ordered if row["reason"] == "step_limit"]
    result = {"high": ordered[-1], "median": ordered[(len(ordered) - 1) // 2], "low": ordered[0]}
    if distinctive:
        result["failure"] = distinctive[-1]
    if limited:
        result["limit"] = limited[-1]
    return result
