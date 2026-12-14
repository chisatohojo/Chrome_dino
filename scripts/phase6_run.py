"""Benchmark public courses, freeze Phase 6, and consume the isolated holdout once."""

import argparse
import os
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from phase3_2_train import session
from phase3_train import resource_samples
from phase4_0_train import resources
from phase5_stage import gpu_info
from phase5_train import configure
from phase6_archive import BASE, candidates, video_candidates

from chrome_dino.agents import AGENTS
from chrome_dino.dqn_evaluation import load_weights
from chrome_dino.dqn_training import ChromeBatch, digest_file
from chrome_dino.evaluation import locked_env, save_json
from chrome_dino.evaluation_seeds import derive, phase1_seeds, prepare_vault
from chrome_dino.final_evaluation import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    COUNT,
    LIMIT,
    PASS_LEVELS,
    PROTOCOL,
    SCORE_LEVELS,
    SPEED_BANDS,
    EpisodeMetrics,
    commit_episode,
    ledger,
    unique_policies,
    written_courses,
)
from chrome_dino.genetic_training import read
from chrome_dino.neat_training import load_model
from chrome_dino.pixel_env import locked_pixel_env

PAIRS = (
    ("DQN", "DDQN", "ABCDEF", (1_000_000,)),
    ("DDQN", "HDDQN", "DEF", (1_000_000,)),
    ("HDDQN", "G995", "DEF", (1_000_000,)),
    ("HDDQN", "PER", "DEF", (1_000_000,)),
    ("GA", "NEAT", "ABC", (1_000_000, 2_000_000)),
    ("HDDQN", "CNN", "DEF", (1_000_000,)),
)
FINGERPRINT_FILES = (
    "scripts/phase6_archive.py",
    "scripts/phase6_run.py",
    "src/chrome_dino/final_evaluation.py",
    "src/chrome_dino/agents.py",
    "src/chrome_dino/chromium_bridge.js",
    "src/chrome_dino/chromium_browser.py",
    "src/chrome_dino/chromium_env.py",
    "src/chrome_dino/chromium_observation.py",
    "src/chrome_dino/pixel_env.py",
    "src/chrome_dino/cnn.py",
    "src/chrome_dino/dqn.py",
    "src/chrome_dino/dqn_evaluation.py",
    "src/chrome_dino/dqn_training.py",
    "src/chrome_dino/ddqn_diagnostics.py",
    "src/chrome_dino/evaluation.py",
    "src/chrome_dino/evaluation_seeds.py",
    "src/chrome_dino/genetic.py",
    "src/chrome_dino/neat_training.py",
    "src/chrome_dino/neuroevolution.py",
    "docs/FINAL_EVALUATION_PROTOCOL.md",
)


def available_memory():
    return psutil.virtual_memory().available / 1024**2


def runtime_versions():
    return {
        name: version(name)
        for name in ("torch", "numpy", "neat-python", "gymnasium", "websocket-client")
    }


class Policy:
    def __init__(self, root, candidate, device):
        self.candidate = candidate
        self.group = candidate["group"]
        self.device = device
        self.agents = {}
        if candidate["path"] is not None:
            path = root.parent / candidate["path"]
            if digest_file(path) != candidate["sha256"]:
                raise ValueError("frozen policy SHA-256 changed")
            self.model, _ = (load_model if self.group == "neat" else load_weights)(path)
            if self.group in ("mlp", "cnn"):
                self.model.to(device)

    def reset(self, lane, split, index):
        if self.group == "baseline":
            name = self.candidate["name"]
            spec = self.candidate["configuration"]
            agent = AGENTS[name](**spec["config"])
            if agent.spec() != spec:
                raise ValueError("historical baseline spec changed")
            agent.reset(derive(f"agent/{split}/{name}", index))
            self.agents[lane] = agent

    def actions(self, lanes, observations):
        if self.group == "baseline":
            return [
                int(self.agents[lane].act(obs))
                for lane, obs in zip(lanes, observations, strict=True)
            ]
        if self.group in ("ga", "neat"):
            return [self.model.act(obs) for obs in observations]
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(observations)).to(self.device)
            return self.model(batch).argmax(1).tolist()


def group_key(candidate):
    return candidate["name"] if candidate["group"] == "baseline" else candidate["group"]


def environment(candidate):
    return locked_pixel_env if candidate["group"] == "cnn" else locked_env


def benchmark_cell(root, candidate, device, workers, benchmark_ticks=480):
    free = available_memory()
    if free < 1750 + 440 * workers:
        return {"skipped": "available memory below startup guard", "available_mib": free}
    policy = Policy(root, candidate, device)
    reference = Policy(root, candidate, "cpu") if device == "cuda" else None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with resource_samples() as samples, ChromeBatch(workers, environment(candidate)) as batch:
        initial = perf_counter() - start
        seeds = phase1_seeds()["development"]
        lane_ids = list(range(workers))
        epoch = max(1, workers)
        starts = [perf_counter() for _ in lane_ids]
        observed = [env.reset(seed=seeds[i])[0] for i, env in enumerate(batch.envs)]
        reset_times = [perf_counter() - i for i in starts]
        for i in lane_ids:
            policy.reset(i, "development", i)
        parity = 0
        probe = {}
        inference = 0.0
        started = perf_counter()
        for tick in range(benchmark_ticks):
            now = perf_counter()
            actions = policy.actions(lane_ids, observed)
            inference += perf_counter() - now
            if tick % 8 == 0 and reference is not None:
                probe[tick] = ([item.copy() for item in observed], actions)
            for slot, (obs, _, term, trunc, _) in enumerate(batch.step(actions)):
                if term or trunc:
                    env = batch.envs[slot]
                    index = epoch % len(seeds)
                    policy.reset(slot, "development", index)
                    reset_at = perf_counter()
                    obs, _ = env.reset(seed=seeds[index])
                    reset_times.append(perf_counter() - reset_at)
                    epoch += 1
                observed[slot] = obs
        elapsed = perf_counter() - started
        for obs, predicted in probe.values():
            parity += sum(
                a != b for a, b in zip(reference.actions(lane_ids, obs), predicted, strict=True)
            )
    steps = benchmark_ticks * workers
    return {
        "model": candidate["id"],
        "workers": workers,
        "device": device,
        "steps": steps,
        "steps_s": steps / elapsed,
        "seconds": elapsed,
        "inference_us_per_action": inference * 1e6 / steps,
        "initial_seconds": initial,
        "reset_median_ms": float(np.median(reset_times) * 1000),
        "available_before_mib": free,
        "available_after_mib": available_memory(),
        "resources": resources(samples),
        "samples": len(samples),
        "gpu": gpu_info(),
        "cuda_peak_mib": torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None,
        "cuda_parity_actions": len(probe) * workers,
        "cuda_action_mismatches": parity,
    }


def benchmark(root, records):
    output = root / "benchmark.json"
    if output.exists():
        return read(output)
    representatives = {
        "mlp": "DQN-C/1000000/selected",
        "cnn": "CNN-D/1000000/selected",
        "ga": "GA-C/1000000/selected",
        "neat": "NEAT-C/1000000/selected",
    }
    items = [
        c for c in records if c["id"] == representatives.get(c["group"]) or c["group"] == "baseline"
    ]
    trials, chosen = {}, {}
    for candidate in items:
        group = group_key(candidate)
        trials[group] = runs = {}
        devices = (
            ("cpu", "cuda")
            if candidate["group"] in ("cnn", "mlp") and torch.cuda.is_available()
            else ("cpu",)
        )
        for workers in (1, 2, 4, 8):
            for device in devices:
                key = f"{device}-{workers}"
                path = root / "benchmark" / group / f"{key}.json"
                result = (
                    read(path)
                    if path.exists()
                    else benchmark_cell(root, candidate, device, workers)
                )
                if not path.exists():
                    save_json(path, result)
                runs[key] = result
                print(
                    "benchmark",
                    group,
                    key,
                    result.get("steps_s", result.get("skipped")),
                    flush=True,
                )
        approved = [
            r for r in runs.values() if "skipped" not in r and not r["cuda_action_mismatches"]
        ]
        fastest = max(approved, key=lambda r: r["steps_s"])
        practical = [r for r in approved if r["steps_s"] >= 0.95 * fastest["steps_s"]]
        best = min(practical, key=lambda r: (r["device"] != "cpu", r["workers"], -r["steps_s"]))
        chosen[group] = {
            k: best[k] for k in ("device", "workers", "steps_s", "inference_us_per_action")
        }
    result = {"trials": trials, "chosen": chosen}
    save_json(output, result)
    return result


def freeze(root):
    path = root / "frozen.json"
    if path.exists():
        return check_freeze(root)
    records, panel = candidates(root)
    performance = benchmark(root, records)
    for candidate in records:
        group = group_key(candidate)
        candidate["inference"] = {
            "kind": candidate["group"],
            "device": performance["chosen"][group]["device"],
            "workers": performance["chosen"][group]["workers"],
        }
    unique = unique_policies(records)
    representative = [c for c in records if c["id"] in unique.values()]
    value = {
        "protocol": PROTOCOL,
        "base_commit": BASE,
        "final_panel_commitment": panel,
        "pre_freeze_final_evaluations": 0,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
            "unit": "paired course",
            "percentiles": [2.5, 97.5],
        },
        "primary_pairs": [
            {
                "left": a,
                "right": b,
                "lineages": list(lineages),
                "budgets": list(budgets),
                "roles": ["selected", "end"],
            }
            for a, b, lineages, budgets in PAIRS
        ],
        "metrics": {
            "primary": "median_score",
            "quantiles": [5, 10, 25, 75, 90, 95],
            "score_levels": list(SCORE_LEVELS),
            "streak_lengths": list(PASS_LEVELS),
            "speed_bands": list(SPEED_BANDS),
            "speed_at_first_approach": True,
            "night_at_first_approach": True,
            "learning_success_score_greater_than": 42,
            "drawdown": "relative peak-to-later-low development8 median",
            "normalized_auc": "trapezoidal time average of development8 median through last complete point",
            "lineage_rank": "median of lineage medians for each role and budget",
        },
        "runtime": runtime_versions(),
        "sources": {name: digest_file(Path(name)) for name in FINGERPRINT_FILES},
        "benchmark_sha256": digest_file(root / "benchmark.json"),
        "candidates": records,
        "video_candidates": video_candidates(records),
        "estimate": {
            "candidates": len(records),
            "unique_policies": len(unique),
            "episodes": len(unique) * COUNT,
            "worst_case_transitions": len(unique) * COUNT * LIMIT,
            "episode_storage_plan_bytes": len(unique) * COUNT * 512 * 1024,
            "validation_based_transitions": (
                round(
                    COUNT
                    * sum(
                        (c["prior_validation"] or {"mean_steps": LIMIT})["mean_steps"]
                        for c in representative
                    )
                )
            ),
        },
    }
    save_json(path, value)
    save_json(root / "freeze-receipt.json", {"sha256": digest_file(path), "phase": PROTOCOL})
    print("frozen", value["estimate"], flush=True)
    return value


def check_freeze(root):
    path = root / "frozen.json"
    value = read(path)
    receipt = read(root / "freeze-receipt.json")
    if receipt != {"sha256": digest_file(path), "phase": PROTOCOL}:
        raise ValueError("freeze receipt differs from the evaluation manifest")
    if value["runtime"] != runtime_versions():
        raise ValueError("runtime dependencies differ from the freeze")
    if any(digest_file(Path(path)) != sha for path, sha in value["sources"].items()):
        raise ValueError("evaluation or protocol code differs from the freeze")
    return value


def reset_lane(browser, slot, index, seeds):
    env = browser.envs[slot]
    obs, _ = env.reset(seed=seeds[index])
    return EpisodeMetrics(index, env.state), obs


def play(browser, policy, seeds, planned, persist):
    remaining = iter(planned)
    active = {}

    def reserve(slots):
        loading = {}
        for slot in slots:
            index = next(remaining, None)
            if index is not None:
                policy.reset(slot, "final", index)
                loading[slot] = browser.pool.submit(reset_lane, browser, slot, index, seeds)
        active.update({slot: task.result() for slot, task in loading.items()})

    reserve(range(browser.n))
    while active:
        slots = list(active)
        actions = policy.actions(slots, [active[i][1] for i in slots])
        previous = [browser.envs[i].state for i in slots]
        futures = [
            browser.pool.submit(browser.envs[i].step, action)
            for i, action in zip(slots, actions, strict=True)
        ]
        ended = []
        for i, action, before, future in zip(slots, actions, previous, futures, strict=True):
            obs, reward, term, trunc, info = future.result()
            game = browser.envs[i].state
            tracker, _ = active[i]
            tracker.step(action, reward, before, game)
            if term or trunc:
                persist(tracker.index, tracker.finish(game, info["end_reason"]))
                active.pop(i)
                ended.append(i)
            else:
                active[i] = tracker, obs
        reserve(ended)


def evaluate(root, frozen, vault):
    mark = root / "evaluated.json"
    if mark.exists():
        return read(mark)
    if not vault.is_file():
        raise FileNotFoundError("the original final seed vault is unavailable")
    seeds_manifest = prepare_vault(vault)
    if seeds_manifest["final_commitment"] != frozen["final_panel_commitment"]:
        raise ValueError("the final seed vault differs from the registered commitment")
    seeds = read(vault)["final"]
    commitment = digest_file(root / "frozen.json")
    planned = [c for c in frozen["candidates"] if c["representative"] == c["id"]]
    # Long-running numeric policies start first. Browser pools are reused by workers and observation type.
    schedule = sorted(
        planned, key=lambda c: (c["group"] == "cnn", c["inference"]["workers"], c["group"], c["id"])
    )
    started = perf_counter()
    clock = root / "evaluation-segments.jsonl"
    with ledger(root / "episodes.sqlite3", commitment) as db:
        completed = 0
        with ExitStack() as stack:
            pool_key = None
            for candidate in schedule:
                key = candidate["policy"]
                written = written_courses(db, key)
                remaining = [index for index in range(COUNT) if index not in written]
                if not remaining:
                    completed += COUNT
                    continue
                case = candidate["inference"]
                workers = case["workers"]
                current = (candidate["group"] == "cnn", workers)
                if current != pool_key:
                    stack.close()
                    if available_memory() < 1200 + 320 * workers:
                        raise MemoryError(
                            "insufficient available RAM to reopen the frozen browser pool"
                        )
                    browsers = stack.enter_context(ChromeBatch(workers, environment(candidate)))
                    pool_key = current
                policy = Policy(root, candidate, case["device"])
                point = perf_counter()
                transitions = 0
                print("start", candidate["id"], len(written), COUNT, flush=True)

                def persist(index, row, policy_key=key):
                    nonlocal transitions
                    commit_episode(db, policy_key, index, row)
                    transitions += row["steps"]

                try:
                    play(browsers, policy, seeds, remaining, persist)
                finally:
                    import json

                    with clock.open("a", encoding="utf-8") as log:
                        log.write(
                            json.dumps(
                                {
                                    "policy": key,
                                    "seconds": perf_counter() - point,
                                    "transitions": transitions,
                                }
                            )
                            + "\n"
                        )
                if written_courses(db, key) != set(range(COUNT)):
                    raise ValueError("evaluation did not complete the policy holdout")
                completed += COUNT
                print(
                    "complete",
                    candidate["id"],
                    completed,
                    frozen["estimate"]["episodes"],
                    flush=True,
                )
        total = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
    if total != frozen["estimate"]["episodes"]:
        raise ValueError("holdout ledger coverage differs from the freeze")
    data = {
        "freeze_sha256": commitment,
        "policies": len(planned),
        "episodes": total,
        "final_count": COUNT,
        "final_session_seconds": perf_counter() - started,
    }
    save_json(mark, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("--vault", type=Path)
    parser.add_argument("stage", choices=("freeze", "evaluate", "all"))
    args = parser.parse_args()
    configure()
    vault = (
        args.vault or Path(os.environ["LOCALAPPDATA"]) / "ChromeDinoResearch/phase1-v1-final.json"
    )
    with session(args.root):
        if args.stage == "freeze":
            freeze(args.root)
        elif args.stage == "evaluate":
            evaluate(args.root, check_freeze(args.root), vault)
        else:
            evaluate(args.root, freeze(args.root), vault)


if __name__ == "__main__":
    main()
