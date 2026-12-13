"""Prepare, smoke test, and run the nine matched Phase 3.1 budgets in order."""

import argparse
import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from shutil import disk_usage

import torch
from phase3_train import run

from chrome_dino.dqn import DQNConfig
from chrome_dino.dqn_evaluation import record_network
from chrome_dino.dqn_training import digest_state, write_event
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.exploration_seeds import ORDER, allocate


def settings(config, name):
    return replace(
        config,
        algorithm="dqn" if name.startswith("DQN-") else "double_dqn",
        exploration_mode="action_hold"
        if name == "smoke" or name.startswith("HDDQN-")
        else "per_tick",
    )


def execute(root, config, plan, name, budget, resume=None, **diagnostics):
    metadata = root / name / "manifest.json"
    completed = root / name / f"complete-{budget:07d}.json"
    if completed.is_file():
        recorded = json.loads(metadata.read_text(encoding="utf-8"))
        if recorded["seeds_sha256"] != digest_state(plan[name]) or recorded["dqn"] != asdict(
            config
        ):
            raise ValueError("completed experiment uses other conditions")
        return
    if resume is None and metadata.exists():
        paths = sorted(
            (root / name / "full").glob("*.pt"), key=lambda path: int(path.stem.split("-")[0])
        )
        if not paths:
            raise RuntimeError(
                f"no complete checkpoint for {name}; preserve the failed attempt in a separate directory before retrying"
            )
        resume = paths[-1]

    def report(status, **data):
        write_event(
            log,
            {
                "run": name,
                "status": status,
                "budget": budget,
                "utc": datetime.now(UTC).isoformat(),
                **data,
            },
        )

    with (root / "lifecycle.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        report("resumed" if resume else "started", checkpoint=resume.name if resume else None)
        try:
            if disk_usage(root).free < 2 * 1024**3:
                raise RuntimeError("insufficient disk space for a run and its checkpoints")
            run(root, config, plan, name, budget, resume, telemetry=True, **diagnostics)
        except BaseException as exc:
            report("interrupted", error_type=type(exc).__name__, failure=str(exc))
            raise
        else:
            report("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase3_1.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--vault", type=Path, required=True)
    commands.add_parser("smoke")
    commands.add_parser("train")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = DQNConfig.load(args.config)
    root = args.root
    if args.command == "prepare":
        allocate(root, [Path(f"outputs/phase{p}/training-seeds.json") for p in (2, 3)], args.vault)
        return
    plan = json.loads((root / "training-seeds.json").read_text(encoding="utf-8"))["runs"]
    if args.command == "smoke":
        execute(root, config, plan, "smoke", 16_000)
        execute(root, config, plan, "smoke", 20_000)
        weights = root / "smoke/weights/0020000.pt"
        seed = phase1_seeds()["development"][0]
        evidence = {}
        for mode, epsilon in (("greedy", 0.0), ("exploring", 1.0)):
            path = root / "smoke-evidence" / mode
            if not (path / "verified.json").is_file():
                record_network(path, weights, seed, epsilon=epsilon)
            evidence[mode] = json.loads((path / "verified.json").read_text(encoding="utf-8"))
        save_json(root / "smoke.json", evidence)
    else:
        if not (root / "smoke.json").is_file():
            raise ValueError("smoke validation required before main training")
        for name in ORDER:
            execute(root, settings(config, name), plan, name, 1_000_000)
        save_json(
            root / "trained.json", {"order": ORDER, "transitions": 9_000_000, "updates": 2_227_500}
        )


if __name__ == "__main__":
    main()
