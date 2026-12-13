"""Pair Phase 3.2 runs with immutable control allocations and warm-up evidence."""

import json
from dataclasses import asdict
from itertools import chain, count

import torch

from .chromium_browser import chrome_seed
from .ddqn_pairing import tensor_digest
from .dqn import DQN
from .dqn_evaluation import load_weights
from .dqn_training import digest_state
from .evaluation import save_json
from .evaluation_seeds import check_distinct, derive, prepare_vault

PAIRS = tuple((f"HDDQN-{letter}", f"G995-{letter}") for letter in "DEF")
RUNS = tuple(name for _, name in PAIRS)


def confirm_pair(config, baseline, name, spec, control_overrides=None):
    archived, checkpoint = load_weights(baseline / name / "weights/0000000.pt")
    manifest = checkpoint["manifest"]
    if control_overrides is None:
        if config.gamma != 0.995:
            raise ValueError("expected Phase 3.2 gamma")
        control_overrides = {"gamma": 0.99}
    if manifest["dqn"] != {**asdict(config), **control_overrides}:
        raise ValueError(f"unexpected paired configuration difference: {name}")
    if (
        manifest["seeds_sha256"] != digest_state(spec)
        or checkpoint["step"]
        or checkpoint["updates"]
    ):
        raise ValueError(f"invalid initial weights or allocation: {name}")
    initialized = DQN(config, spec["initialization"]).online.state_dict()
    for key, old in archived.state_dict().items():
        torch.testing.assert_close(initialized[key], old, atol=0, rtol=0)
    return {
        "allocation_sha256": digest_state(spec),
        "initial_tensor_sha256": tensor_digest(initialized),
    }


def allocate(
    root,
    prior,
    vault,
    config,
    *,
    smoke_count=512,
    pairs=PAIRS,
    namespace="phase3-2",
    control_overrides=None,
):
    if smoke_count < 1:
        raise ValueError("positive smoke allocation required")
    path = root / "training-seeds.json"
    if path.exists() or not vault.is_file():
        raise ValueError("new allocation path and the original seed vault are required")
    archives = [json.loads((p / "training-seeds.json").read_text(encoding="utf-8")) for p in prior]
    public = prepare_vault(vault)
    if any(item["final_commitment"] != public["final_commitment"] for item in archives):
        raise ValueError("seed vault commitment differs from the frozen experiment")
    final = json.loads(vault.read_text(encoding="utf-8"))["final"]
    occupied = set(
        chain(
            final,
            *public["phase1"].values(),
            *(r["environment"] for item in archives for r in item["runs"].values()),
        )
    )
    check_distinct(occupied)
    effective = set(map(chrome_seed, occupied))
    smoke = []
    for i in count():
        seed = derive(f"{namespace}/smoke/environment", i)
        mapped = chrome_seed(seed)
        if mapped not in effective:
            effective.add(mapped)
            smoke.append(seed)
        if len(smoke) == smoke_count:
            break
    check_distinct(chain(occupied, smoke))
    runs = {
        "smoke": {
            "environment": smoke,
            **{
                mode: derive(f"{namespace}/smoke/{mode}", 0)
                for mode in ("initialization", "exploration", "sampling", "hold")
            },
        }
    }
    paired = {}
    for old, new in pairs:
        spec = archives[-1]["runs"][old]
        paired[new] = confirm_pair(config, prior[-1], old, spec, control_overrides)
        runs[new] = spec
    save_json(root / "pairing.json", paired)
    save_json(path, {"runs": runs, "final_commitment": public["final_commitment"]})


def warmup_signature(rows, cutoff):
    return [
        r
        for r in rows
        if r["step"] <= cutoff and r["kind"] in ("episode", "exploration", "warmup_active")
    ]


def confirm_warmup(baseline, new_replay, cutoff, prior_rows, new_rows):
    archived = baseline["replay"]
    if archived["size"] < cutoff or archived["cursor"] != archived["size"]:
        raise ValueError("control checkpoint no longer contains the original warm-up")
    if new_replay.size != cutoff or new_replay.cursor != cutoff:
        raise ValueError("current replay does not end exactly at warm-up")
    tensors = {}
    for name, expected in archived["arrays"].items():
        observed = torch.from_numpy(new_replay.arrays[name][:cutoff])
        torch.testing.assert_close(observed, expected[:cutoff], atol=0, rtol=0)
        tensors[name] = observed
    complete = warmup_signature(new_rows, cutoff)
    if complete != warmup_signature(prior_rows, cutoff):
        raise ValueError("warm-up logs differ in episode or hold telemetry")
    return {
        "transitions": cutoff,
        "transition_tensor_sha256": tensor_digest(tensors),
        "events_sha256": digest_state(complete),
        "completed_episodes": sum(r["kind"] == "episode" for r in complete),
    }
