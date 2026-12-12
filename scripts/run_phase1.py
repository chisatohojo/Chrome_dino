"""Prepare, run, freeze, and verify Phase 1 evaluation artifacts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from chrome_dino.agents import AGENTS
from chrome_dino.chromium_replay import record_episode, verify_replay
from chrome_dino.config import EpisodeConfig, ExperimentConfig
from chrome_dino.evaluation import (
    aggregate,
    atomic_text,
    evaluate,
    locked_env,
    manifest,
    read_episodes,
    representatives,
    run_episode,
    save_json,
)
from chrome_dino.evaluation_seeds import PHASE1_COUNTS, prepare_vault


def publish(root, split, rows, wall):
    atomic_text(root / split / "episodes.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    results = {
        name: aggregate([row for row in rows if row["agent"]["id"] == name]) for name in AGENTS
    }
    groups = {}
    for row in rows:
        groups.setdefault(row["environment_seed"], []).append(row["course_entries"])
    prefixes_differ = depths = 0
    for courses in groups.values():
        depth = min(map(len, courses))
        depths += depth
        prefixes_differ += len({json.dumps(trace[:depth]) for trace in courses}) > 1
    audit = {
        "seed_groups": len(groups),
        "shared_depth_total": depths,
        "groups_with_prefix_difference": prefixes_differ,
    }
    summary = {"agents": results, "course_audit": audit, "current_invocation_seconds": wall}
    save_json(root / split / "summary.json", summary)
    lines = [
        f"# {split}",
        "",
        "| Agent | Mean | Median | SD | IQR | Min | Max | Survival (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, v in results.items():
        lines.append(
            f"| {name} | {v['mean']:.2f} | {v['median']:.2f} | {v['std']:.2f} | {v['iqr']:.2f} | "
            f"{v['min']} | {v['max']} | {v['mean_survival_s']:.2f} |"
        )
    atomic_text(root / split / "summary.md", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def capture_examples(root, meta):
    rows = read_episodes(root, "validation")
    out = root / "representatives"
    selected = representatives(rows)
    # Keep an explicit failed random baseline for later video work.
    random_rows = [
        row for row in rows if row["agent"]["id"] == "random" and row["reason"] == "collision"
    ]
    if random_rows:
        selected["random_failure"] = representatives(random_rows)["median"]
    report = {}
    recorded = {}
    with locked_env(meta["build_condition"] == "unvalidated", meta["browser"]) as env:
        for category, row in selected.items():
            key = row["agent"]["id"], row["episode"], category == "random_failure"
            if key in recorded:
                report[category] = recorded[key]
                continue
            path = out / f"{category}.jsonl"
            if not path.is_file():
                observation, _ = env.reset(seed=row["environment_seed"])
                with record_episode(path, env, snapshots=category == "random_failure") as recorder:
                    replayed = run_episode(
                        env,
                        meta,
                        row["split"],
                        row["agent"]["id"],
                        row["episode"],
                        row["environment_seed"],
                        capture=recorder,
                        initial=observation,
                    )
                    if {**replayed, "seconds": row["seconds"]} != row:
                        raise ValueError(f"evaluation did not reproduce for {category}")
            frames = out / "random_failure_frames"
            result = verify_replay(
                path,
                frames=frames if category == "random_failure" and not frames.exists() else None,
            )
            if (result["tick"], result["score"], result["reason"]) != (
                row["steps"],
                row["score"],
                row["reason"],
            ):
                raise ValueError(f"representative replay outcome differs for {category}")
            report[category] = {
                "agent": row["agent"]["id"],
                "episode": row["episode"],
                "replay": path.name,
                "collision_estimate": row["collision_estimate"],
                **result,
            }
            recorded[key] = report[category]
    save_json(out / "index.json", report)


def _endurance_worker(root, meta, jobs):
    with locked_env(meta["build_condition"] == "unvalidated", meta["browser"]) as env:
        env.config = ExperimentConfig(episode=EpisodeConfig(36_000))
        extended = {**meta, "settings": asdict(env.config)}
        for name, index, seed in jobs:
            row = run_episode(env, extended, "validation", name, index, seed)
            row["split"] = "endurance"
            save_json(root / "endurance" / "episodes" / name / f"{index:03}.json", row)


def endurance(root, meta, workers):
    if json.loads((root / "frozen.json").read_text()) != meta:
        raise ValueError("endurance requires the frozen evaluation")
    jobs = [
        (name, index, seed)
        for index, seed in enumerate(meta["seed_manifest"]["phase1"]["validation"][:8])
        for name in AGENTS
    ]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        results = [
            pool.submit(_endurance_worker, root, meta, jobs[i::workers]) for i in range(workers)
        ]
        for result in results:
            result.result()
    rows = [
        json.loads((root / "endurance" / "episodes" / name / f"{index:03}.json").read_text())
        for name, index, _ in jobs
    ]
    publish(root, "endurance", rows, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase1"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.toml"))
    parser.add_argument("--allow-unvalidated", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--vault", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("split", choices=PHASE1_COUNTS)
    run.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    sub.add_parser("freeze")
    sub.add_parser("capture")
    long_run = sub.add_parser("endurance")
    long_run.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    root = args.root
    seeds = root / "seeds.json"
    if args.command == "prepare":
        public = prepare_vault(args.vault)
        if seeds.is_file() and json.loads(seeds.read_text(encoding="utf-8")) != public:
            raise ValueError("the provided vault differs from the experiment's commitment")
        save_json(seeds, public)
        return
    public = json.loads(seeds.read_text(encoding="utf-8"))
    if public.keys() != {"protocol", "phase1", "final_count", "final_commitment"}:
        raise ValueError("evaluation accepts only the public seed manifest")
    meta = manifest(root, args.config, seeds, args.allow_unvalidated)
    if args.command == "run":
        started = perf_counter()
        rows = evaluate(root, meta, args.split, args.workers)
        publish(root, args.split, rows, perf_counter() - started)
    elif args.command == "freeze":
        read_episodes(root, "development")
        save_json(root / "frozen.json", meta)
    elif args.command == "capture":
        capture_examples(root, meta)
    else:
        endurance(root, meta, args.workers)


if __name__ == "__main__":
    main()
