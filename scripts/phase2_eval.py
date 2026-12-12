"""Evaluate Phase 2 checkpoints and produce verified, replay-aligned NN traces."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import psutil
import torch

from chrome_dino.dqn_evaluation import (
    MAIN,
    assess_run,
    by_step,
    growth,
    paired_validation,
    record_network,
)
from chrome_dino.dqn_training import ChromeBatch
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds


def watch(root: Path, n: int, minutes: int):
    deadline = monotonic() + minutes * 60
    completed = set()
    with ChromeBatch(n) as browser:
        while monotonic() < deadline:
            for name in ("smoke", "pilot", *MAIN):
                weights = by_step(root / name)
                if not weights or name in completed:
                    continue
                end = {"smoke": 20_000, "pilot": 100_000}.get(name, 1_000_000)
                finished = (root / name / f"complete-{end:07d}.json").is_file()
                assess_run(root, browser, name, finalize=finished and name in MAIN)
                if finished:
                    completed.add(name)
            if all(name in completed for name in MAIN):
                return
            sleep(4)
    raise TimeoutError("the configured evaluation wait expired; saved results can be reused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--environments", type=int, choices=(1, 2, 4), default=2)
    commands = parser.add_subparsers(dest="command", required=True)
    waiting = commands.add_parser("watch")
    waiting.add_argument("--minutes", type=int, default=100)
    commands.add_parser("growth")
    commands.add_parser("smoke-replay")
    compare = commands.add_parser("paired")
    compare.add_argument("baseline", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.root
    if args.command == "watch":
        n = args.environments
        if psutil.virtual_memory().available < (740 * n + 1600) * 1024**2:
            raise RuntimeError("insufficient available RAM for evaluation Chrome instances")
        watch(root, n, args.minutes)
    elif args.command == "growth":
        growth(root)
    elif args.command == "smoke-replay":
        seed = phase1_seeds()["development"][0]
        record_network(root / "smoke-evidence", by_step(root / "smoke")[20_000], seed, png=False)
    else:
        save_json(root / "evaluation" / "paired.json", paired_validation(root, args.baseline))


if __name__ == "__main__":
    main()
