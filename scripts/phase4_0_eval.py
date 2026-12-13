"""Evaluate champions on the fixed public courses and verify collective replay inputs."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp
from time import sleep

import torch
from phase3_2_train import session
from phase4_0_history import complete_references

from chrome_dino.chromium_replay import verify_replay
from chrome_dino.ddqn_diagnostics import EncounterTracker
from chrome_dino.dqn_evaluation import eval_path, evaluate_model, record_network
from chrome_dino.dqn_training import ChromeBatch, digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.genetic_training import RUNS, publish_model, read

BUDGETS = (0, 10_000, 25_000, 50_000, *range(100_000, 2_000_001, 100_000))
MAJOR = (0, 100_000, 500_000, 1_000_000, 1_500_000, 2_000_000)
TARGETS = (1_000_000, 2_000_000)


def generations(root, name):
    return {
        data["step"]: data
        for path in sorted((root / name / "generations").glob("*.json"))
        if (data := read(path))
    }


def assessment_plan(rows):
    steps = sorted({0, *rows})
    mapped = {budget: steps[bisect_right(steps, budget) - 1] for budget in BUDGETS}
    periodic = {step for step, row in rows.items() if (row["generation"] + 1) % 5 == 0}
    return mapped, sorted({*mapped.values(), *periodic})


def weight_path(root, name, rows, step, suffix=".pt"):
    filename = (f"{rows[step]['generation']:05d}" if step else "initial") + suffix
    return root / name / "weights" / filename


def merit(data):
    summary = data["summary"]
    return summary["median"], summary["mean"], -data["step"]


def develop(root, name, browser, *, suffix=".pt"):
    rows = generations(root, name)
    mapping, candidates = assessment_plan(rows)

    def evaluate(step, count):
        return evaluate_model(
            browser,
            weight_path(root, name, rows, step, suffix),
            "development",
            count,
            eval_path(root, name, step, "development", count),
        )

    small = {step: evaluate(step, 8) for step in candidates}
    leading = {
        budget: max((small[step] for step in candidates if step <= budget), key=merit)["step"]
        for budget in TARGETS
    }
    full = {
        step: evaluate(step, 32)
        for step in sorted({*leading.values(), *(mapping[b] for b in MAJOR)})
    }

    def frozen(step):
        return {
            "step": step,
            "generation": rows[step]["generation"] if step else -1,
            "sha256": digest_file(weight_path(root, name, rows, step, suffix)),
        }

    decision = {
        "budget_map": {str(budget): step for budget, step in mapping.items()},
        "dev8_candidates": candidates,
        "dev32_candidates": sorted(full),
        "dev8_leader": {str(b): s for b, s in leading.items()},
        "budgets": {},
        "final_evaluation_count": 0,
    }
    for budget in TARGETS:
        selected = max((result for step, result in full.items() if step <= budget), key=merit)
        decision["budgets"][str(budget)] = {
            "selected": frozen(selected["step"]),
            "last_complete": frozen(mapping[budget]),
        }
    path = root / "evaluation" / name / "selection.json"
    if path.is_file() and read(path) != decision:
        raise ValueError(f"frozen development selection differs for {name}")
    if not path.is_file():
        save_json(path, decision)
    return decision


def validate(root, name, browser, decision, *, suffix=".pt"):
    rows = generations(root, name)
    frozen = {
        row["step"]: row["sha256"]
        for budget in decision["budgets"].values()
        for row in budget.values()
    }
    results = {}
    for step, sha in sorted(frozen.items()):
        weights = weight_path(root, name, rows, step, suffix)
        if digest_file(weights) != sha:
            raise ValueError(f"frozen validation weights differ for {name} at {step}")
        results[step] = evaluate_model(
            browser,
            weights,
            "validation",
            64,
            eval_path(root, name, step, "validation", 64),
        )
    return results


def successful_checkpoint(root, name, step, generation):
    # Read the generation slice before any breeding can happen.
    candidates = sorted((root / name / "full").glob(f"{step:07d}-generation*.pt"))
    path = candidates[0] if candidates else root / name / "full/0000000-initial.pt"
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if not (generation == checkpoint["generation"] and step == checkpoint["step"]):
        raise ValueError("requested GA generation has no complete checkpoint")
    return checkpoint


def spawns(path):
    events = []
    prior = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["record"] == "end":
                return events, row["tick"]
            if row["record"] != "step":
                continue
            items = row["state"]["obstacles"]
            if items and items[-1]["x"] >= 600 and (not prior or items[-1]["x"] > prior[-1]["x"]):
                events.append({"tick": row["tick"], "speed": row["state"]["speed"], **items[-1]})
            prior = items
    raise ValueError("group replay has no footer")


def replay_achievements(path):
    tracker = EncounterTracker()
    speed = 0.0
    previous = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["record"] != "step":
                continue
            state = row["state"]
            if previous is not None:
                tracker.observe(previous)
            tracker.advance(state)
            speed = max(speed, state["speed"])
            previous = state
    passed = Counter(event["kind"] for event in tracker.encounters if event["outcome"] == "passed")
    return {"peak_speed": speed, "obstacles_passed": dict(passed)}


def compare_courses(replays):
    courses, ends = zip(*(spawns(path) for path in replays), strict=True)
    overlap = min(ends)
    truncated = [[row for row in course if row["tick"] <= overlap] for course in courses]
    count = 0
    for entries in zip(*truncated):
        if any(entry != entries[0] for entry in entries[1:]):
            break
        count += 1
    aligned = count > 0 and all(len(course) == count for course in truncated)
    return {
        "shared_spawn_prefix": count,
        "shared_overlap_ticks": overlap if aligned else None,
        "trajectory_ticks": list(ends),
        "spawns": list(courses),
        "display_mode": "independent_replays_shared_spawn_prefix"
        if aligned
        else "individual_panels",
    }


def record_individual(root, name, state, generation, rank, individual):
    base = root / "growth" / name / f"gen-{generation:05d}"
    uid = individual["id"]
    weights = base / "weights" / f"{uid:05d}.pt"
    step = state["step"]
    publish_model(
        weights,
        state["manifest"],
        step,
        generation,
        individual,
        state["genes"][individual["index"]].numpy(),
    )
    path = base / f"{uid:05d}"
    if not (path / "verified.json").is_file():
        work = Path(mkdtemp(prefix=f".{uid}-incomplete-", dir=base))
        record_network(work, weights, phase1_seeds()["development"][0])
        work.rename(path)
    verification = read(path / "verified.json")
    if verification["weights_sha256"] != digest_file(weights):
        raise ValueError("recorded genetic replay checksum differs")
    return {
        "generation": generation,
        "step": step,
        "rank": rank,
        "individual": individual,
        "directory": path.relative_to(root).as_posix(),
        **replay_achievements(path / "replay.jsonl"),
        **verification,
    }


def growth(root, decisions):
    report = {}
    for name, decision in decisions.items():
        rows = generations(root, name)
        stages = {
            "untrained": 0,
            "early": min(rows),
            "middle": decision["budget_map"]["1000000"],
            "selected": decision["budgets"]["2000000"]["selected"]["step"],
            "final": max(rows),
        }
        recorded = {}
        for step in sorted(set(stages.values())):
            generation = rows[step]["generation"] if step else 0
            state = successful_checkpoint(root, name, step, generation)
            if step == 0:
                members = [{**r, "index": i} for i, r in enumerate(state["population"])]
                generation = -1
            else:
                members = rows[step]["ranked"]
            picks = (0, (len(members) - 1) // 2, len(members) - 1)
            population = [
                record_individual(
                    root, name, state, generation, i + 1 if step else None, members[i]
                )
                for i in picks
            ]
            comparisons = compare_courses(
                [root / row["directory"] / "replay.jsonl" for row in population]
            )
            recorded[step] = {"population": population, "comparison": comparisons}
        report[name] = {
            "stages": stages,
            "groups": {str(step): data for step, data in recorded.items()},
        }
    path = root / "growth" / "index.json"
    save_json(path, report)
    return report


def render_representatives(root, report, validated):
    initial = report[RUNS[0]]["groups"]["0"]["population"][0]
    name, _ = max(
        ((name, max(runs.values(), key=merit)) for name, runs in validated.items()),
        key=lambda pair: merit(pair[1]),
    )
    final_group = report[name]
    # Render a growth example from the same lineage as the strongest validation run.
    selected = final_group["groups"][str(final_group["stages"]["selected"])]["population"][0]
    renders = {}
    for label, item in (("initial", initial), ("selected", selected)):
        directory = root / item["directory"]
        destination = directory / "png"
        if not destination.is_dir():
            verify_replay(directory / "replay.jsonl", frames=destination)
        frames = len(list(destination.glob("*.png")))
        if frames != item["tick"] + 1:
            raise ValueError("PNG count differs from the 60 Hz replay")
        renders[label] = {
            "fps": 60,
            "frames": frames,
            "directory": destination.relative_to(root).as_posix(),
            "peak_speed": item["peak_speed"],
            "obstacles_passed": item["obstacles_passed"],
        }
    save_json(root / "growth" / "renders.json", renders)


def evaluate_history(root, workers):
    history = root / "history"
    history.mkdir(exist_ok=True)
    ready = history / "comparison.json"
    while not ready.is_file():
        try:
            with session(history):
                if not ready.is_file():
                    with ChromeBatch(workers) as browser:
                        complete_references(root, browser)
            return
        except RuntimeError as exc:
            if str(exc) != "training or evaluation is already active in this output directory":
                raise
            sleep(10)


def develop_frozen_run(root, name, workers):
    if read(root / name / "complete.json")["step"] != 2_000_000:
        raise ValueError("complete this run's original training budget first")
    destination = root / "evaluation" / name
    destination.mkdir(parents=True, exist_ok=True)
    with session(destination), ChromeBatch(workers) as browser:
        return develop(root, name, browser)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-0"))
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 4))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--historical-only", action="store_true")
    stage.add_argument("--develop-run", choices=RUNS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.root
    if args.historical_only:
        evaluate_history(root, args.workers)
        return
    if args.develop_run:
        develop_frozen_run(root, args.develop_run, args.workers)
        return
    with session(root):
        if read(root / "trained.json")["total_transitions"] != 6_000_000:
            raise ValueError("finish all original training budgets first")
        decisions = {name: develop_frozen_run(root, name, args.workers) for name in RUNS}
        with ChromeBatch(args.workers) as browser:
            results = {name: validate(root, name, browser, decisions[name]) for name in RUNS}
        report = growth(root, decisions)
        render_representatives(root, report, results)
        evaluate_history(root, args.workers)
        save_json(
            root / "evaluated.json",
            {
                "models": {name: len(data) for name, data in results.items()},
                "validation_episodes": 64 * sum(map(len, results.values())),
                "final_episodes": 0,
            },
        )


if __name__ == "__main__":
    main()
