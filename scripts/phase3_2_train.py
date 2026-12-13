"""Execute the matched discount trial with exclusive ownership of its output root."""

import argparse
import msvcrt
from contextlib import contextmanager
from pathlib import Path

import torch
from phase3_1_train import execute
from phase3_eval import load
from plot_phase2 import events

from chrome_dino.discount_experiment import PAIRS, allocate, confirm_warmup
from chrome_dino.dqn import DQNConfig
from chrome_dino.dqn_evaluation import record_network
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds


@contextmanager
def session(root):
    with (root / "experiment.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(
                "training or evaluation is already active in this output directory"
            ) from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def warmup_check(base, root, old, name, cutoff, replay, learner):
    if learner.updates:
        raise ValueError("warm-up check must precede the first optimizer update")
    path = base / old / "full/0100000.pt"
    control = torch.load(path, map_location="cpu", weights_only=True)
    result = confirm_warmup(control, replay, cutoff, events(base / old), events(root / name))
    destination = root / name / "warmup-proof.json"
    if destination.exists() and load(destination) != result:
        raise ValueError("warm-up proof has changed")
    if not destination.exists():
        save_json(destination, result)


def smoke(root, config, plan):
    execute(root, config, plan, "smoke", 16_000, detailed_diagnostics=True)
    execute(root, config, plan, "smoke", 20_000, detailed_diagnostics=True)
    path = root / "smoke/weights"
    initial = torch.load(path / "0000000.pt", weights_only=True)["online"]
    weights = path / "0020000.pt"
    updated = torch.load(weights, weights_only=True)["online"]
    delta = max((updated[key] - initial[key]).abs().max().item() for key in updated)
    if not delta > 0 or any(not value.isfinite().all() for value in updated.values()):
        raise RuntimeError("smoke weights did not change or were non-finite")
    evidence = root / "smoke-evidence"
    if not (evidence / "verified.json").exists():
        record_network(evidence, weights, phase1_seeds()["development"][0])
    save_json(
        root / "smoke.json",
        {"maximum_weight_delta": delta, "replay": load(evidence / "verified.json")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-2"))
    parser.add_argument("--control", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase3_2.toml"))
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
    with session(root):
        if args.command == "prepare":
            allocate(
                root,
                [Path("outputs/phase2"), Path("outputs/phase3"), args.control],
                args.vault,
                config,
            )
            return
        plan = load(root / "training-seeds.json")["runs"]
        if args.command == "smoke":
            smoke(root, config, plan)
            return
        if not (root / "smoke.json").is_file():
            raise ValueError("verify the independent smoke budget first")
        for old, new in PAIRS:

            def check(replay, learner, old=old, new=new):
                warmup_check(args.control, root, old, new, config.warmup, replay, learner)

            execute(
                root, config, plan, new, 1_000_000, warmup_check=check, detailed_diagnostics=True
            )
        save_json(
            root / "trained.json",
            {"runs": [name for _, name in PAIRS], "transitions": 3_000_000, "updates": 742_500},
        )


if __name__ == "__main__":
    main()
