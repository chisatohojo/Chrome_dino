"""Explicit matched triplets using training seeds disjoint from earlier phases."""

import json
from itertools import chain, count

from .chromium_browser import chrome_seed
from .evaluation import save_json
from .evaluation_seeds import check_distinct, derive, prepare_vault

GROUPS = ("DQN", "DDQN", "HDDQN")
LETTERS = "DEF"
ORDER = tuple(
    f"{group}-{letter}" for i, letter in enumerate(LETTERS) for group in GROUPS[i:] + GROUPS[:i]
)


def allocate(root, historical, vault, *, episodes=8200, smoke_count=512):
    path = root / "training-seeds.json"
    if path.exists():
        raise FileExistsError(path)
    if not vault.is_file():
        raise FileNotFoundError(vault)
    previous = [json.loads(p.read_text(encoding="utf-8")) for p in historical]
    valid = prepare_vault(vault)
    if any(item["final_commitment"] != valid["final_commitment"] for item in previous):
        raise ValueError("evaluation vault does not match earlier experiments")
    secret = json.loads(vault.read_text(encoding="utf-8"))["final"]
    reserved = set(
        chain(
            secret,
            *valid["phase1"].values(),
            *(row["environment"] for item in previous for row in item["runs"].values()),
        )
    )
    check_distinct(reserved)
    occupied = set(map(chrome_seed, reserved))
    packs = {}
    for label, size in (("smoke", smoke_count), *((letter, episodes) for letter in LETTERS)):
        environment = []
        for i in count():
            seed = derive(f"phase3-1/{label}/environment", i)
            mapped = chrome_seed(seed)
            if mapped not in occupied:
                occupied.add(mapped)
                environment.append(seed)
            if len(environment) == size:
                break
        packs[label] = {
            "environment": environment,
            **{
                key: derive(f"phase3-1/{label}/{key}", 0)
                for key in ("initialization", "exploration", "sampling", "hold")
            },
        }
    check_distinct(chain(reserved, *(row["environment"] for row in packs.values())))
    runs = {name: packs[name[-1]] for name in ORDER}
    save_json(
        path,
        {
            "runs": {"smoke": packs["smoke"], **runs},
            "final_commitment": valid["final_commitment"],
            "order": ORDER,
        },
    )
