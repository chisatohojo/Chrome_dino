"""Run the paired Double DQN training budget sequentially with resource measurements."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import psutil
import torch

from chrome_dino.ddqn_pairing import MAIN, allocate
from chrome_dino.dqn import DQN, Batch, DQNConfig
from chrome_dino.dqn_evaluation import by_step, record_network
from chrome_dino.dqn_training import train
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds


@contextmanager
def resource_samples():
    root = psutil.Process()
    stop = Event()
    rows = []

    def collect():
        psutil.cpu_percent()
        while not stop.wait(1):
            rss = 0
            for proc in [root, *root.children(recursive=True)]:
                try:
                    rss += proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            rows.append(
                (psutil.cpu_percent(), rss / 1024**2, psutil.virtual_memory().available / 1024**2)
            )

    worker = Thread(target=collect, daemon=True)
    worker.start()
    try:
        yield rows
    finally:
        stop.set()
        worker.join()


def run(root, config, plan, name, budget, resume=None, *, telemetry=False, **diagnostics):
    if psutil.virtual_memory().available < 3650 * 1024**2:
        raise RuntimeError("available RAM is below the two-browser guard (3650 MiB)")
    with resource_samples() as samples:
        result = train(
            root / name,
            name,
            plan[name],
            config,
            budget,
            resume=resume,
            telemetry=telemetry,
            **diagnostics,
        )
    if samples:
        stats = {
            field: {"median": median(values), "min": min(values), "max": max(values)}
            for field, values in zip(
                ("system_cpu_pct", "tree_rss_mib", "available_mib"), zip(*samples), strict=True
            )
        }
    else:
        stats = {}
    save_json(
        root / name / f"resources-{budget:07d}.json",
        {"progress": result, "samples": len(samples), "resources": stats},
    )


def benchmark(config):
    obs = torch.linspace(-1, 1, config.batch * 27).reshape(config.batch, 27)
    actions = torch.arange(config.batch) % 3
    flags = torch.zeros(config.batch, dtype=torch.bool)
    batch = Batch(obs, actions, obs[:, 0], obs.flip(1), flags, flags)
    results = {mode: [] for mode in ("dqn", "double_dqn")}
    for trial in range(6):
        for mode in list(results)[:: 1 if trial % 2 == 0 else -1]:
            learner = DQN(replace(config, algorithm=mode), 420)
            for _ in range(100):
                learner.update(batch)
            start = perf_counter()
            for _ in range(1000):
                learner.update(batch)
            results[mode].append((perf_counter() - start) * 1000)
    return {
        mode: {"trials_us_per_update": times, "median_us_per_update": median(times)}
        for mode, times in results.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase3.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--vault", type=Path, required=True)
    sub.add_parser("smoke")
    sub.add_parser("benchmark")
    training = sub.add_parser("train")
    training.add_argument("name", choices=MAIN)
    training.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = DQNConfig.load(args.config)
    root = args.root
    if args.command == "prepare":
        allocate(args.phase2, root, args.vault, config)
    elif args.command == "benchmark":
        output = root / "update-benchmark.json"
        if output.exists():
            raise FileExistsError(output)
        save_json(output, benchmark(config))
    else:
        plan = json.loads((root / "training-seeds.json").read_text(encoding="utf-8"))["runs"]
        if args.command == "train":
            run(root, config, plan, args.name, 1_000_000, args.resume)
        else:
            run(root, config, plan, "smoke", 16_000)
            run(root, config, plan, "smoke", 20_000, root / "smoke/full/0016000.pt")
            weights = by_step(root / "smoke")
            initial = torch.load(weights[0], weights_only=True)["online"]
            trained = torch.load(weights[20_000], weights_only=True)["online"]
            changed = max((initial[k] - trained[k]).abs().max().item() for k in initial)
            if changed <= 0:
                raise RuntimeError("Double DQN weights did not change")
            evidence = record_network(
                root / "smoke-evidence", weights[20_000], phase1_seeds()["development"][0]
            )
            save_json(
                root / "smoke.json", {"max_weight_delta": changed, "verified_replay": evidence}
            )


if __name__ == "__main__":
    main()
