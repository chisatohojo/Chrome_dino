"""Allocate training-only seeds with the evaluation vault used by the custodian."""

import json
from itertools import chain
from pathlib import Path

from .chromium_browser import chrome_seed
from .evaluation import save_json
from .evaluation_seeds import check_distinct, derive, prepare_vault

RUNS = {
    "cpu-bench-1": 256,
    "cpu-bench-2": 256,
    "cpu-bench-4": 256,
    "cuda-bench-2": 256,
    "smoke": 512,
    "pilot": 1800,
    "DQN-A": 8200,
    "DQN-B": 8200,
    "DQN-C": 8200,
}


def prepare_training(vault: Path, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    public = prepare_vault(vault)
    private = json.loads(vault.read_text(encoding="utf-8"))["final"]
    used = set(map(chrome_seed, chain.from_iterable([*public["phase1"].values(), private])))
    plan = {}
    for name, count in RUNS.items():
        seeds = []
        index = 0
        while len(seeds) < count:
            seed = derive(f"phase2/environment/{name}", index)
            index += 1
            mapped = chrome_seed(seed)
            if mapped not in used:
                used.add(mapped)
                seeds.append(seed)
        plan[name] = {
            "environment": seeds,
            **{
                mode: derive(f"phase2/{mode}/{name}", 0)
                for mode in ("initialization", "exploration", "sampling")
            },
        }
    check_distinct(
        chain.from_iterable(
            [
                *public["phase1"].values(),
                private,
                *[row["environment"] for row in plan.values()],
            ]
        )
    )
    save_json(path, {"runs": plan, "final_commitment": public["final_commitment"]})
