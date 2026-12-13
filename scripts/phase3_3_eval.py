"""Freeze Phase 3.3 policies and publish prioritized experience diagnostics."""

import argparse
from pathlib import Path

import torch
from phase3_2_eval import evaluate, publish
from phase3_2_train import session
from phase3_3_train import PAIRS, RUNS
from phase3_eval import load
from plot_phase2 import events

from chrome_dino.dqn import DQNConfig
from chrome_dino.evaluation import save_json
from chrome_dino.priority_diagnostics import drawdown_context, priority_intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("outputs/phase3-3"), type=Path)
    parser.add_argument("--control", default=Path("outputs/phase3-1"), type=Path)
    parser.add_argument("--out", default=Path("docs/results/phase3-3"), type=Path)
    parser.add_argument("--config", default=Path("configs/phase3_3.toml"), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = DQNConfig.load(args.config)
    with session(args.root):
        evaluate(args.root, RUNS)
        publish(
            args.root,
            args.control,
            args.out,
            config,
            pairs=PAIRS,
            auxiliary=("benchmark-uniform", "benchmark-prioritized"),
            history=("phase3", "phase3-1", "phase3-2"),
        )
        draws = {name: priority_intervals(events(args.root / name)) for name in RUNS}
        runs = load(args.out / "metrics.json")["runs"]
        for name, data in draws.items():
            data["drawdown_context"] = drawdown_context(data, runs[name])
        save_json(args.out / "priority.json", draws)
        save_json(args.out / "performance.json", load(args.root / "performance.json"))


if __name__ == "__main__":
    main()
