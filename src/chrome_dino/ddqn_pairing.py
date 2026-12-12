"""Build the explicitly paired Phase 3 training allocation at the seed vault."""

import hashlib
import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path

import torch

from .chromium_browser import chrome_seed
from .dqn import DQN
from .dqn_evaluation import load_weights
from .dqn_training import digest_state, normalized_manifest
from .evaluation import save_json
from .evaluation_seeds import check_distinct, derive, prepare_vault

PAIRS = tuple((f"DQN-{letter}", f"DDQN-{letter}") for letter in "ABC")
MAIN = tuple(second for _, second in PAIRS)


def tensor_digest(parameters):
    digest = hashlib.sha256()
    for name, tensor in parameters.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_initial(phase2: Path, name, spec, config):
    baseline, checkpoint = load_weights(phase2 / name / "weights" / "0000000.pt")
    manifest = normalized_manifest(checkpoint["manifest"])
    if manifest["seeds_sha256"] != digest_state(spec) or manifest["experiment"] != name:
        raise ValueError(f"Phase 2 seed allocation does not match {name}")
    if manifest["dqn"] != {**asdict(config), "algorithm": "dqn"}:
        raise ValueError(
            f"Phase 2 configuration differs from the paired Phase 3 configuration: {name}"
        )
    learner = DQN(config, spec["initialization"])
    initial, frozen = learner.online.state_dict(), baseline.state_dict()
    for key in initial:
        torch.testing.assert_close(initial[key], frozen[key], rtol=0, atol=0)
    return tensor_digest(initial)


def allocate(phase2: Path, phase3: Path, vault: Path, config):
    path = phase3 / "training-seeds.json"
    if path.exists():
        raise FileExistsError(path)
    if not vault.is_file():
        raise FileNotFoundError(vault)
    original = json.loads((phase2 / "training-seeds.json").read_text(encoding="utf-8"))
    public = prepare_vault(vault)
    if public["final_commitment"] != original["final_commitment"]:
        raise ValueError("wrong final-evaluation vault for the Phase 2 allocation")
    private = json.loads(vault.read_text(encoding="utf-8"))["final"]
    occupied = list(
        chain(
            private,
            *public["phase1"].values(),
            *(r["environment"] for r in original["runs"].values()),
        )
    )
    check_distinct(occupied)
    mapped = set(map(chrome_seed, occupied))
    smoke = []
    for i in range(1024):
        seed = derive("phase3/smoke/environment", i)
        if chrome_seed(seed) not in mapped:
            mapped.add(chrome_seed(seed))
            smoke.append(seed)
        if len(smoke) == 512:
            break
    if len(smoke) != 512:
        raise RuntimeError("insufficient independent smoke seeds")
    check_distinct([*occupied, *smoke])
    runs = {
        "smoke": {
            "environment": smoke,
            **{
                mode: derive(f"phase3/smoke/{mode}", 0)
                for mode in ("initialization", "exploration", "sampling")
            },
        }
    }
    evidence = {}
    for before, after in PAIRS:
        spec = original["runs"][before]
        runs[after] = spec
        evidence[after] = {
            "paired_to": before,
            "initial_tensor_sha256": verify_initial(phase2, before, spec, config),
            "allocation_sha256": digest_state(spec),
        }
    save_json(path, {"runs": runs, "final_commitment": original["final_commitment"]})
    save_json(phase3 / "pairing.json", evidence)
