"""Execute the matched PER runs with the previous phase's ownership and resume checks."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from phase3_1_train import execute
from phase3_2_train import session, smoke, warmup_check
from phase3_eval import load

from chrome_dino.discount_experiment import allocate
from chrome_dino.dqn import DQN, DQNConfig, Replay
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import derive
from chrome_dino.prioritized_replay import PrioritizedReplay

PAIRS = tuple((f"HDDQN-{letter}", f"PER-{letter}") for letter in "DEF")
RUNS = tuple(new for _, new in PAIRS)


def microbenchmark(config):
    prior = PrioritizedReplay(config.capacity, 39, config.priority_alpha, config.priority_epsilon)
    uniform = Replay(config.capacity, 39)
    for ring in (prior, uniform):
        ring.size = ring.capacity
        for array in ring.arrays.values():
            array.fill(0)
    rng = np.random.default_rng(771)
    raw = rng.uniform(0.02, 3, config.capacity)
    prior.tree.restore(raw, raw**config.priority_alpha)
    update_set = [rng.integers(0, config.capacity, config.batch) for _ in range(1010)]
    errors = rng.normal(size=config.batch)
    result = {}
    for mode, ring in (("uniform", uniform), ("prioritized", prior)):
        learner = DQN(replace(config, replay_mode=mode), 550)

        def sample(ring=ring, mode=mode):
            return (
                ring.sample(config.batch, beta=0.7)
                if mode == "prioritized"
                else ring.sample(config.batch)
            )

        draw = sample()

        def optimize(mode=mode, draw=draw, learner=learner):
            if mode == "prioritized":
                learner.update(draw.batch, importance=draw.weights)
            else:
                learner.update(draw)

        timers = {"sample_us": lambda _: sample(), "optimizer_us": lambda _: optimize()}
        if mode == "prioritized":
            timers["priority_update_us"] = lambda index: prior.update_priorities(
                update_set[index], errors
            )
        measurements = {}
        for name, operation in timers.items():
            trials = []
            for _ in range(5):
                for n in range(10):
                    operation(n)
                start = perf_counter()
                for n in range(10, 1010):
                    operation(n)
                trials.append((perf_counter() - start) * 1000)
            measurements[name] = {"median": median(trials), "trials": trials}
        ram = sum(values.nbytes for values in ring.arrays.values())
        if mode == "prioritized":
            ram += sum(
                values.nbytes for values in (ring.tree.total, ring.tree.minimum, ring.tree.maximum)
            )
        result[mode] = {"timings": measurements, "buffer_bytes": ram}
    return result


def benchmark(root, config, plan):
    destination = root / "performance.json"
    if destination.is_file():
        return
    micro = microbenchmark(config)
    spec = {
        "environment": plan["smoke"]["environment"][512:],
        **{
            key: derive(f"phase3-3/benchmark/{key}", 0)
            for key in ("initialization", "exploration", "sampling", "hold")
        },
    }
    runs = {}
    for mode in ("uniform", "prioritized"):
        name = f"benchmark-{mode}"
        execute(
            root,
            replace(config, warmup=0, replay_mode=mode),
            {name: spec},
            name,
            6000,
            detailed_diagnostics=True,
        )
        runs[mode] = load(root / name / "resources-0006000.json")
    save_json(
        destination,
        {"capacity": config.capacity, "batch": config.batch, "micro": micro, "chrome": runs},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-3"))
    parser.add_argument("--control", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase3_3.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--vault", type=Path, required=True)
    for name in ("benchmark", "smoke", "train"):
        commands.add_parser(name)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = DQNConfig.load(args.config)
    if config.replay_mode != "prioritized" or config.gamma != 0.99:
        raise ValueError("Phase 3.3 requires prioritized replay and gamma 0.99")
    root, control = args.root, args.control
    with session(root):
        if args.command == "prepare":
            prior = [Path("outputs") / name for name in ("phase2", "phase3", "phase3-2")]
            allocate(
                root,
                [*prior, control],
                args.vault,
                config,
                smoke_count=768,
                pairs=PAIRS,
                namespace="phase3-3",
                control_overrides={"replay_mode": "uniform"},
            )
            return
        plan = load(root / "training-seeds.json")["runs"]
        if args.command == "benchmark":
            benchmark(root, config, plan)
            return
        plan["smoke"]["environment"] = plan["smoke"]["environment"][:512]
        if args.command == "smoke":
            smoke(root, config, plan)
            return
        if not (root / "smoke.json").is_file():
            raise ValueError("verify the independent smoke budget first")
        for old, name in PAIRS:

            def check(replay, learner, old=old, name=name):
                warmup_check(control, root, old, name, config.warmup, replay, learner)

            execute(
                root, config, plan, name, 1_000_000, warmup_check=check, detailed_diagnostics=True
            )
        save_json(
            root / "trained.json", {"runs": RUNS, "transitions": 3_000_000, "updates": 742_500}
        )


if __name__ == "__main__":
    main()
