"""Complete the deferred Phase 5 evaluation, audit, tests, report, and publication."""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

import psutil
from phase4_0_finish import publish, verify
from phase5_stage import gpu_info

from chrome_dino.genetic_training import read

BASE = "57f886450e2024129f520b68c4187777be93f866"
FILES = (
    "AGENTS.md",
    "README.md",
    "configs/phase5.toml",
    "docs/CNN_ARCHITECTURE.md",
    "docs/PHASE_5_REPORT.md",
    "docs/ROADMAP.md",
    "docs/results/phase5",
    "docs/images/phase5",
    "scripts/phase5_audit.py",
    "scripts/phase5_diagnostics.py",
    "scripts/phase5_eval.py",
    "scripts/phase5_finish.py",
    "scripts/phase5_report.py",
    "scripts/phase5_stage.py",
    "scripts/phase5_train.py",
    "src/chrome_dino/__init__.py",
    "src/chrome_dino/chromium_bridge.js",
    "src/chrome_dino/chromium_env.py",
    "src/chrome_dino/cnn.py",
    "src/chrome_dino/cnn_replay.py",
    "src/chrome_dino/cnn_training.py",
    "src/chrome_dino/dqn.py",
    "src/chrome_dino/dqn_evaluation.py",
    "src/chrome_dino/dqn_training.py",
    "src/chrome_dino/pixel_env.py",
    "tests/test_cnn.py",
)


def monitor(root, pid):
    try:
        trainer = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    print(f"Waiting for Phase 5 training process {pid}", flush=True)
    with (root / "gpu-samples.jsonl").open("a", encoding="utf-8", buffering=1) as stats:
        while trainer.is_running():
            active = next(
                (
                    name
                    for name in ("CNN-F", "CNN-E", "CNN-D", "pilot", "smoke")
                    if (root / name / "manifest.json").exists()
                    and not (
                        root
                        / name
                        / (
                            "complete-1000000.json"
                            if name.startswith("CNN-")
                            else "complete-0050000.json"
                            if name == "pilot"
                            else "complete-0020000.json"
                        )
                    ).exists()
                ),
                "setup",
            )
            try:
                stats.write(
                    json.dumps(
                        {
                            "utc": datetime.now(UTC).isoformat(),
                            "run": active,
                            "ram_available_mib": psutil.virtual_memory().available / 1024**2,
                            **gpu_info(),
                        }
                    )
                    + "\n"
                )
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print(f"GPU sample was unavailable: {error}", flush=True)
            sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.after_pid:
        monitor(root, args.after_pid)
    progress = read(root / "trained.json")
    if (progress["transitions"], progress["updates"]) != (3_000_000, 742_500):
        raise ValueError("complete the original three study budgets before publishing")
    for stage in ("eval", "audit"):
        subprocess.run(
            [sys.executable, "-u", f"scripts/phase5_{stage}.py", "--root", str(root)], check=True
        )
    verify(root)
    subprocess.run(
        [sys.executable, "-u", "scripts/phase5_report.py", "--root", str(root)], check=True
    )
    if args.publish:
        publish(
            root,
            base=BASE,
            phase_files=FILES,
            message="Run paired pixel-only CNN Double DQN experiment",
        )


if __name__ == "__main__":
    main()
