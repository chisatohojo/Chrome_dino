"""Evaluate the paired exploration trial and publish fixed-model diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median, stdev
from time import perf_counter

import numpy as np
import torch
from phase3_eval import common_panel, greedy_diagnostics, load, metric_set, score_pairs, snapshots
from plot_phase2 import events, exploration_diagnostics

from chrome_dino.action_hold import ActionHold
from chrome_dino.ddqn_diagnostics import replay_distribution, target_gap
from chrome_dino.ddqn_pairing import tensor_digest
from chrome_dino.dqn import QNetwork, choose
from chrome_dino.dqn_evaluation import assess_run, by_step, load_weights, record_network
from chrome_dino.dqn_training import ChromeBatch, digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.exploration_metrics import (
    decision_summary,
    first_attainment,
    fixed_epsilon_study,
    warmup_summary,
)
from chrome_dino.exploration_seeds import GROUPS, LETTERS, ORDER


def evaluate(root):
    if not (root / "trained.json").exists():
        raise ValueError("all training budgets must be complete")
    with ChromeBatch(2) as browser:
        for name in ORDER:
            assess_run(root, browser, name, finalize=True)


def policy_benchmark():
    actor = QNetwork().eval()
    obs = np.zeros((2, 27), dtype=np.float32)

    @torch.inference_mode()
    def greedy(indices):
        return actor(torch.from_numpy(obs[indices])).argmax(1).tolist()

    result = {"per_tick": [], "action_hold": []}
    for repeat in range(6):
        runs = list(result)[:: 1 if repeat % 2 == 0 else -1]
        for name in runs:
            rng = np.random.default_rng(repeat + 400)
            held = ActionHold(2, 1, 12, rng, np.random.default_rng(repeat + 401))
            started = perf_counter()
            for i in range(5100):
                if i == 100:
                    started = perf_counter()
                if name == "per_tick":
                    choose(actor, obs, 0.05, rng)
                else:
                    held.decide(2, 0.05, greedy)
            result[name].append((perf_counter() - started) * 200)
    return {k: {"trials_us_per_two_slots": v, "median_us": median(v)} for k, v in result.items()}


def historical_pairs(phase3):
    archive = load(phase3)["runs"]
    return {name: archive[name] for name in archive}


def score_deltas(values):
    fields = (
        "selected_validation_median",
        "final_validation_median",
        "retention",
        "drawdown",
        "auc_mean_score",
    )
    return {
        key: {
            "median_delta": median([right[key] - left[key] for left, right in values]),
            "deltas": [right[key] - left[key] for left, right in values],
            "sample_std": stdev(right[key] - left[key] for left, right in values),
        }
        for key in fields
    }


def compare_baselines(metrics, raw_baseline):
    baseline = {}
    with raw_baseline.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            baseline.setdefault(row["agent"]["id"], {})[row["environment_seed"]] = row["score"]
    result = {}
    for name, (splits, _, _) in metrics.items():
        result[name] = {}
        for row in splits["validation64"]:
            scores = {episode["environment_seed"]: episode["score"] for episode in row["episodes"]}
            peers = {}
            for label, old in baseline.items():
                if old.keys() != scores.keys():
                    raise ValueError("baseline validation seed set is different")
                delta = [value - old[seed] for seed, value in scores.items()]
                counts = Counter(np.sign(delta))
                peers[label] = {
                    "median_difference": median(delta),
                    "wins": counts[1],
                    "ties": counts[0],
                    "losses": counts[-1],
                }
            result[name][str(row["step"])] = peers
    return result


def growth(root, metrics):
    seed = phase1_seeds()["development"][0]
    runs = {}
    for group in GROUPS:
        name = f"{group}-D"
        stages = {
            "untrained": 0,
            "warmup": 10_000,
            "early": 100_000,
            "middle": 500_000,
            "selected": metrics[name][1]["selected_step"],
            "late": 900_000,
            "final": 1_000_000,
        }
        evidence = {}
        paths = by_step(root / name)
        for step in sorted(set(stages.values())):
            path = root / "growth" / name / f"{step:07d}"
            if not (path / "verified.json").is_file():
                record_network(path, paths[step], seed)
            evidence[str(step)] = load(path / "verified.json")
        runs[name] = {"stages": stages, "episodes": evidence}
    path = root / "growth" / "HDDQN-D-exploration"
    weights = by_step(root / "HDDQN-D")[metrics["HDDQN-D"][1]["selected_step"]]
    if not (path / "verified.json").is_file():
        record_network(path, weights, seed, epsilon=0.3)
    return {"growth": runs, "example": load(path / "verified.json")}


def buffer_comparison(root, phase2):
    panel = common_panel(phase2)
    online, target = QNetwork().eval(), QNetwork().eval()
    rows = {}
    for name in ORDER:
        rows[name] = {}
        for path in snapshots(root, name):
            weights = torch.load(path, weights_only=True, map_location="cpu")
            replay = weights["replay"]
            online.load_state_dict(weights["online"])
            target.load_state_dict(weights["target"])
            rows[name][str(weights["step"])] = {
                "replay": replay_distribution(replay),
                "target_gap": target_gap(
                    online, target, panel, weights["manifest"]["dqn"]["gamma"]
                ),
            }
    return rows


def collect_outputs(root, phase2, archive, destination, raw_baseline):
    old = historical_pairs(archive)
    metrics = {name: metric_set(root, name) for name in ORDER}
    runtime = {name: load(root / name / "resources-1000000.json") for name in ORDER}
    weights, curves, allocation, warmup, intervals = {}, {}, {}, {}, {}
    for name in ("smoke", *ORDER):
        weights[name] = [
            {
                "file": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest_file(path),
            }
            for path in sorted((root / name).glob("*/*.pt"))
        ]
        if name == "smoke":
            continue
        run = root / name
        initial, checkpoint = load_weights(run / "weights/0000000.pt")
        allocation[name] = {
            "initial_tensor_sha256": tensor_digest(initial.state_dict()),
            "allocation_sha256": checkpoint["manifest"]["seeds_sha256"],
        }
        splits, decision, stable = metrics[name]
        curves[name] = {
            "splits": {
                label: [
                    {k: row[k] for k in ("step", "summary", "weights_sha256")} for row in points
                ]
                for label, points in splits.items()
            },
            "decision": decision,
            "stability": stable,
            "attainment_steps": first_attainment(splits["development8"]),
            "runtime": runtime[name],
            "dqn": checkpoint["manifest"]["dqn"],
        }
        raw = events(run)
        warmup[name] = warmup_summary(raw)
        windows = [r for r in raw if r["kind"] == "exploration"]
        intervals[name] = {
            "windows": [
                {"start": row["start"], "step": row["step"], **decision_summary([row])}
                for row in windows
            ],
            "whole": decision_summary(windows),
            "last100k": decision_summary([row for row in windows if row["start"] >= 900_000]),
        }
        if checkpoint["manifest"]["dqn"]["exploration_mode"] == "action_hold":
            full = torch.load(snapshots(root, name)[-1], weights_only=True, map_location="cpu")
            holds = full["action_hold"]
            intervals[name]["blocks_open_at_budget"] = [
                {"drawn": drawn, "executed": drawn - remaining, "remaining": remaining}
                for drawn, remaining in zip(holds["requested"], holds["remaining"], strict=True)
                if remaining
            ]
    for letter in LETTERS:
        peers = [allocation[f"{group}-{letter}"] for group in GROUPS]
        if any(a != peers[0] for a in peers):
            raise ValueError(f"unmatched initial tensors or seeds for {letter}")
    if len({row["initial_tensor_sha256"] for row in allocation.values()}) != 3:
        raise ValueError("initialization should be independent between D/E/F")
    new_deltas = [
        (curves[f"DQN-{k}"]["stability"], curves[f"DDQN-{k}"]["stability"]) for k in LETTERS
    ]
    old_deltas = [(old[f"DQN-{k}"]["stability"], old[f"DDQN-{k}"]["stability"]) for k in "ABC"]
    held_deltas = [
        (curves[f"DDQN-{k}"]["stability"], curves[f"HDDQN-{k}"]["stability"]) for k in LETTERS
    ]
    report = {
        "historical": old,
        "runs": curves,
        "final_evaluation_count": 0,
        "training_seed_analysis": {
            "historical_dqn_vs_ddqn": score_deltas(old_deltas),
            "new_dqn_vs_ddqn": score_deltas(new_deltas),
            "all_dqn_vs_ddqn": score_deltas(old_deltas + new_deltas),
            "ddqn_vs_hddqn": score_deltas(held_deltas),
        },
        "runs_order": ORDER,
        "evaluation_seed_pairs": {
            "dqn_vs_ddqn": {
                k: score_pairs(metrics[f"DQN-{k}"], metrics[f"DDQN-{k}"]) for k in LETTERS
            },
            "ddqn_vs_hddqn": {
                k: score_pairs(metrics[f"DDQN-{k}"], metrics[f"HDDQN-{k}"]) for k in LETTERS
            },
        },
        "baseline_comparison": compare_baselines(metrics, raw_baseline),
    }
    for name, value in (
        ("metrics", report),
        ("allocation", allocation),
        ("checkpoints", weights),
        ("warmup", warmup),
        ("exploration", intervals),
        ("episode-exploration", exploration_diagnostics(root, ORDER)),
        ("fixed-epsilon", fixed_epsilon_study()),
        ("policy-benchmark", policy_benchmark()),
        ("smoke", load(root / "smoke.json")),
    ):
        save_json(destination / f"{name}.json", value)
    save_json(destination / "buffers.json", buffer_comparison(root, phase2))
    save_json(destination / "growth.json", growth(root, metrics))
    greedy = greedy_diagnostics(root, root, metrics, current=ORDER)
    save_json(destination / "greedy.json", greedy)
    correlations = {}
    for stage in ("selected_step", "end_step"):
        rows = [(row[1][stage], name) for name, row in metrics.items()]
        collected = [
            (
                next(
                    r["summary"]["median"]
                    for r in metrics[name][0]["validation64"]
                    if r["step"] == step
                ),
                greedy[name][str(step)]["return_error"]["overall"],
            )
            for step, name in rows
        ]
        signals = [
            (score, errors["signed_mean"], errors["mae"])
            for score, errors in collected
            if errors["frames"]
        ]
        corr = np.corrcoef(np.array(signals).T)[0, 1:] if len(signals) >= 3 else [np.nan, np.nan]
        correlations[stage] = {
            "runs": len(signals),
            "pearson_signed_error": float(corr[0]) if np.isfinite(corr[0]) else None,
            "pearson_mae": float(corr[1]) if np.isfinite(corr[1]) else None,
        }
    save_json(destination / "q-correlations.json", correlations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--archive", type=Path, default=Path("docs/results/phase3/metrics.json"))
    parser.add_argument(
        "--baseline", type=Path, default=Path("outputs/phase1-eval/validation/episodes.jsonl")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/results/phase3-1"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluate(args.root)
    collect_outputs(args.root, args.phase2, args.archive, args.out, args.baseline)


if __name__ == "__main__":
    main()
