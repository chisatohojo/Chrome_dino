"""Finish NEAT evaluation and publish the verified Phase 4.1 experiment."""

import argparse
import subprocess
import sys
from pathlib import Path

import psutil
from phase4_0_finish import publish, verify

from chrome_dino.genetic_training import read

BASE = "a0c79016c7f010c4b46630b6432076001ae0a4a7"
PHASE_FILES = (
    "AGENTS.md",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "configs/neat.cfg",
    "configs/phase4_1.toml",
    "docs/ROADMAP.md",
    "docs/NEAT_ARCHITECTURE.md",
    "docs/PHASE_4_1_REPORT.md",
    "docs/images/phase4-1",
    "docs/results/phase4-1",
    "scripts/phase4_0_eval.py",
    "scripts/phase4_0_finish.py",
    "scripts/phase4_1_audit.py",
    "scripts/phase4_1_eval.py",
    "scripts/phase4_1_finish.py",
    "scripts/phase4_1_report.py",
    "scripts/phase4_1_train.py",
    "src/chrome_dino/dqn_evaluation.py",
    "src/chrome_dino/genetic_training.py",
    "src/chrome_dino/neat_replay.py",
    "src/chrome_dino/neat_training.py",
    "src/chrome_dino/neuroevolution.py",
    "tests/test_neat.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-1"))
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.after_pid:
        try:
            process = psutil.Process(args.after_pid)
            print(f"Waiting for local training process {process.pid}", flush=True)
            process.wait()
        except psutil.NoSuchProcess:
            pass
    root = args.root
    if read(root / "trained.json")["total_transitions"] != 6_000_000:
        raise ValueError("the original three training budgets are incomplete")
    for stage in ("eval", "audit"):
        subprocess.run(
            [sys.executable, "-u", f"scripts/phase4_1_{stage}.py", "--root", str(root)], check=True
        )
    verify(root)
    subprocess.run(
        [sys.executable, "-u", "scripts/phase4_1_report.py", "--root", str(root)], check=True
    )
    if args.publish:
        publish(
            root,
            base=BASE,
            phase_files=PHASE_FILES,
            message="Run paired NEAT topology evolution experiment",
        )


if __name__ == "__main__":
    main()
