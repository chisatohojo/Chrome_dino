"""Prepare longitudinal footage from existing archived checkpoints."""

import argparse
from pathlib import Path

from phase3_2_train import session
from phase5_train import configure
from phase6_materials import header
from phase7_audit import FREEZE, SOURCE, frozen_source
from phase7_capture import archived
from phase7_render import assets

from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

CHECKPOINTS = {
    "dqn-10k": ("DQN-C", 10_000),
    "dqn-25k": ("DQN-C", 25_000),
    "dqn-mid": ("DQN-C", 500_000),
    "dqn-end": ("DQN-C", 1_000_000),
    "per-e-mid": ("PER-E", 500_000),
    "per-e-late": ("PER-E", 900_000),
    "cnn-d-initial": ("CNN-D", 0),
    "cnn-d-mid": ("CNN-D", 500_000),
    "cnn-f-late": ("CNN-F", 900_000),
    "cnn-f-end": ("CNN-F", 1_000_000),
}
GROUPS = {
    "dqn-c": ("dqn-initial", "dqn-10k", "dqn-25k", "dqn-c", "dqn-mid", "dqn-end"),
    "per-e": ("per-e-mid", "per-e", "per-e-late", "per-e-end"),
    "cnn-d": ("cnn-d-initial", "cnn-d-mid", "cnn-d"),
    "cnn-f": ("cnn-f", "cnn-f-late", "cnn-f-end"),
}


def prepare(root):
    frozen_source()
    catalog = assets(root.parent / "phase7")
    index = read(SOURCE / "video-assets.json")["assets"]
    for name, wanted in CHECKPOINTS.items():
        (entry,) = [
            row for row in index if (row["model_id"], row["training_transitions"]) == wanted
        ]
        catalog[name] = archived(root, name, entry, budget=1_000_000)
    sources = {}
    for name, labels in GROUPS.items():
        seeds = [header(root.parent / catalog[label]["replay"])["seed"] for label in labels]
        sources[name] = {"assets": labels, "same_recorded_seed": len(set(seeds)) == 1}
    save_json(
        root / "manifests/materials.json",
        {"version": 1, "phase6_freeze": FREEZE, "assets": catalog, "longitudinal": sources},
    )
    print("Cinema assets prepared", len(catalog), sources, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    args = parser.parse_args()
    configure()
    with session(args.root):
        prepare(args.root)
