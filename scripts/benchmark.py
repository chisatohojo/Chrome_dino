"""Measure one process per condition on a deterministic workload."""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import psutil

from chrome_dino.config import ExperimentConfig
from chrome_dino.controls import ACTION_KEYS, Action
from chrome_dino.replay import ReplayMetadata, ReplayWriter
from chrome_dino.simulation import Simulator

MODES = ("core", "headless", "rgb_array", "actions", "snapshots")


def measure(mode: str, episodes: int, directory: Path) -> dict:
    rng = random.Random(2026)
    config = ExperimentConfig()
    if mode == "core":
        env = None
        simulator = Simulator(0)
    else:
        from chrome_dino.env import RunnerEnv

        env = RunnerEnv(config, render_mode="rgb_array" if mode == "rgb_array" else None)
        simulator = env.simulator
        if mode == "rgb_array":
            env.reset(seed=0)
            env.render()  # Exclude one-time font and graphics initialization.

    process = psutil.Process()
    rss = process.memory_info().rss
    steps = 0
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        for episode in range(episodes):
            seed = rng.getrandbits(63)
            if env is None:
                simulator.reset(seed)
            else:
                env.reset(seed=seed)
            recording = nullcontext()
            if mode in ("actions", "snapshots"):
                metadata = ReplayMetadata(
                    "phase0-benchmark", seed, config, "agent", mode == "snapshots"
                )
                recording = ReplayWriter(directory / f"{episode}.jsonl", metadata)
            with recording as writer:
                ended = False
                while not ended:
                    roll = rng.randrange(24)
                    action = Action.JUMP if roll == 0 else Action.DUCK if roll == 1 else Action.NOOP
                    if env is None:
                        state = simulator.step(ACTION_KEYS[action])
                        ended = state.crashed or state.frame >= config.episode.max_steps
                    else:
                        _, _, terminated, truncated, info = env.step(action)
                        ended = terminated or truncated
                        if mode == "rgb_array":
                            env.render()
                    if writer is not None:
                        writer.append(action, simulator.state)
                    steps += 1
                    if steps % 256 == 0:
                        rss = max(rss, process.memory_info().rss)
                if writer is not None:
                    writer.finish(info["end_reason"])
        wall = time.perf_counter() - wall_start
        cpu = (time.process_time() - cpu_start) / wall * 100
        return {
            "steps": steps,
            "episodes": episodes,
            "seconds": wall,
            "steps_per_s": steps / wall,
            "episodes_per_s": episodes / wall,
            "cpu_one_logical_pct": cpu,
            "cpu_machine_pct": cpu / psutil.cpu_count(),
            "max_sampled_rss_mib": max(rss, process.memory_info().rss) / (1024 * 1024),
        }
    finally:
        if env is not None:
            env.close()


def measure_chromium(mode: str, episodes: int, directory: Path) -> dict:
    from chrome_dino.chromium_browser import ChromeDinoBrowser
    from chrome_dino.chromium_env import ChromiumEnv
    from chrome_dino.chromium_replay import record_episode

    rng = random.Random(2026)
    steps = 0
    config = ExperimentConfig()
    engine = (
        ChromeDinoBrowser()
        if mode == "core"
        else ChromiumEnv(config, "rgb_array" if mode == "rgb_array" else None)
    )
    with engine:
        engine.reset(seed=0)
        if mode == "rgb_array":
            engine.render()
        root = psutil.Process()

        def memory():
            rss = 0
            for process in [root, *root.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return rss

        rss = memory()
        start = time.perf_counter()
        for episode in range(episodes):
            engine.reset(seed=rng.getrandbits(63))
            recording = (
                record_episode(
                    directory / f"{episode}.jsonl", engine, snapshots=mode == "snapshots"
                )
                if mode in ("actions", "snapshots")
                else nullcontext()
            )
            with recording as record:
                ended = False
                while not ended:
                    roll = rng.randrange(24)
                    action = Action.JUMP if roll == 0 else Action.DUCK if roll == 1 else Action.NOOP
                    keys = ACTION_KEYS[action]
                    if mode == "core":
                        state = engine.step(keys)
                        ended = state["crashed"] or state["tick"] >= config.episode.max_steps
                    else:
                        step = record if record is not None else engine.step_keys
                        _, _, terminated, truncated, _ = step(keys)
                        ended = terminated or truncated
                        if mode == "rgb_array":
                            engine.render()
                    steps += 1
                    if steps % 256 == 0:
                        rss = max(rss, memory())
        wall = time.perf_counter() - start
        return {
            "steps": steps,
            "episodes": episodes,
            "seconds": wall,
            "steps_per_s": steps / wall,
            "episodes_per_s": episodes / wall,
            "max_sampled_tree_rss_mib": max(rss, memory()) / (1024 * 1024),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", choices=("mesa", "chromium"), default="mesa")
    parser.add_argument(
        "--mode", choices=MODES, action="append", help="measure selected conditions"
    )
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.episodes, args.repeat) <= 0:
        parser.error("episode and repeat counts must be positive")
    if args.worker:
        worker = measure if args.engine == "mesa" else measure_chromium
        with tempfile.TemporaryDirectory(prefix="dino-benchmark-") as root:
            print(json.dumps(worker(args.worker, args.episodes, Path(root))))
        return
    results = {}
    for mode in dict.fromkeys(args.mode or MODES):
        runs = []
        for _ in range(args.repeat):
            raw = subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    mode,
                    "--episodes",
                    str(args.episodes),
                    "--engine",
                    args.engine,
                ],
                env=os.environ | {"PYGAME_HIDE_SUPPORT_PROMPT": "1"},
                text=True,
            )
            runs.append(json.loads(raw))
        results[mode] = {
            "median": {
                metric: statistics.median(run[metric] for run in runs) for metric in runs[0]
            },
            "runs": runs,
        }
    checks = {run["steps"] for mode in results.values() for run in mode["runs"]}
    if len(checks) != 1:
        raise RuntimeError("benchmark scenarios advanced different trajectories")
    report = json.dumps(
        {
            "python": sys.version.split()[0],
            "engine": args.engine,
            "logical_cpus": psutil.cpu_count(),
            "packages": {
                name: version(name) for name in ("gymnasium", "numpy", "pygame", "psutil")
            },
            "results": results,
        },
        indent=2,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
