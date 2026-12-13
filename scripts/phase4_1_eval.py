"""Freeze NEAT models, compare paired budgets, and build topology-aware replay evidence."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from phase3_2_train import session
from phase4_0_eval import (
    compare_courses,
    develop,
    generations,
    replay_achievements,
    validate,
    weight_path,
)

from chrome_dino.chromium_replay import verify_replay
from chrome_dino.dqn_evaluation import evaluate_model
from chrome_dino.dqn_training import ChromeBatch, digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.genetic_training import read
from chrome_dino.neat_replay import record
from chrome_dino.neat_training import RUNS, publish_model
from chrome_dino.neuroevolution import genome_from_data


def state_for(root, name, step, generation):
    run = root / name
    reason = "generation" if step else "initial"
    base = f"{step:07d}-{reason}"
    for path in sorted((run / "full").glob(f"{base}*.pt")):
        receipt = run / "receipts" / f"{path.stem}.json"
        if receipt.exists() and digest_file(path) == read(receipt)["sha256"]:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["step"], state["generation"]) == (step, generation):
                return state
    raise ValueError(f"no verified NEAT population at {name}/{step}")


def world_alignment(paths):
    course = compare_courses(paths)
    common = 0
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open(encoding="utf-8")) for path in paths]
        for stream in streams:
            next(stream)
        for lines in zip(*streams):
            ticks = [json.loads(line) for line in lines]
            if any(row["record"] != "step" for row in ticks):
                break
            worlds = [
                tuple(
                    row["state"][key]
                    for key in ("tick", "speed", "distance", "score", "night", "obstacles")
                )
                for row in ticks
            ]
            if any(row != worlds[0] for row in worlds[1:]):
                break
            common = ticks[0]["tick"]
    aligned = (
        course["shared_overlap_ticks"] is not None and common == course["shared_overlap_ticks"]
    )
    return {
        **course,
        "shared_world_prefix_ticks": common,
        "display_mode": "independent_replays_equal_world" if aligned else "individual_panels",
    }


def materialize(root, name, rows, step, identity, seed, *, initial=False):
    generation = 0 if initial else rows[step]["generation"]
    state = state_for(root, name, step, generation)
    uid = identity["id"]
    rank = (
        next((i + 1 for i, row in enumerate(rows[step]["ranked"]) if row["id"] == uid), None)
        if step
        else None
    )
    genome = genome_from_data(uid, state["neat_population"]["genomes"][uid]["graph"])
    shown_gen = -1 if initial else generation
    directory = root / "growth" / name / f"gen-{shown_gen:05d}"
    weights = directory / "weights" / f"{uid:05d}.json"
    publish_model(weights, state["manifest"], step, shown_gen, identity, genome)
    fixed = phase1_seeds()["development"][0]
    path = directory / (f"{uid:05d}" if seed == fixed else f"{uid:05d}-{seed}")
    proof = record(path, weights, seed)
    return {
        "directory": path.relative_to(root).as_posix(),
        "weights": weights.relative_to(root).as_posix(),
        "step": step,
        "generation": shown_gen,
        "rank": rank,
        "individual": identity,
        **proof,
        **replay_achievements(path / "replay.jsonl"),
    }


def initial_identities(population):
    # Rebuild topology metadata for the initial median-index and last newborn before fitness.
    from chrome_dino.neat_training import individual
    from chrome_dino.neuroevolution import NeatPolicy, config_from, restore_population

    config = config_from(Path("configs/neat.cfg"), len(population["genomes"]))
    model = restore_population(config, population)
    ids = sorted(model.population)
    return [
        individual(model, uid, NeatPolicy(model.population[uid], config))
        for uid in (ids[0], ids[(len(ids) - 1) // 2], ids[-1])
    ]


def mutation_examples(root, name, rows, seed):
    kinds = {
        "hidden_node_added": lambda row, member: bool(member["mutation"].get("nodes_added")),
        "connection_changed": lambda row, member: any(
            member["mutation"].get(key)
            for key in ("connections_added", "connections_removed", "connections_toggled")
        ),
        "new_species": lambda row, member: (
            member["species"] in row["transition"].get("species_births", ())
        ),
    }
    examples = {}
    for label, match in kinds.items():
        witness = next(
            (
                (step, member)
                for step, row in rows.items()
                for member in row["ranked"]
                if match(row, member)
            ),
            None,
        )
        if witness is not None:
            examples[label] = materialize(root, name, rows, *witness, seed)
    return examples


def decline_example(root, names):
    seed = phase1_seeds()["development"][0]
    candidates = []
    for name, rows in names.items():
        previous = None
        for step, row in rows.items():
            if previous is not None:
                parent_step, parents = previous
                for child in row["ranked"]:
                    if child["id"] in parents or not any(child["mutation"].values()):
                        continue
                    for uid in set(child["parents"]):
                        if uid in parents:
                            parent = parents[uid]
                            delta = child["fitness"] - parent["fitness"]
                            if delta < 0:
                                candidates.append((delta, name, step, child, parent_step, parent))
            previous = step, {member["id"]: member for member in row["ranked"]}
    tested = 0
    for _, name, step, child, parent_step, parent in sorted(candidates, key=lambda row: row[:3])[
        :20
    ]:
        tested += 1
        rows = names[name]
        parent_replay = materialize(root, name, rows, parent_step, parent, seed)
        child_replay = materialize(root, name, rows, step, child, seed)
        if child_replay["score"] < parent_replay["score"]:
            comparison = world_alignment(
                [root / row["directory"] / "replay.jsonl" for row in (parent_replay, child_replay)]
            )
            return {
                "tested": tested,
                "parent": parent_replay,
                "child": child_replay,
                "comparison": comparison,
            }
    return {"tested": tested}


def growth(root, decisions, validated):
    seed = phase1_seeds()["development"][0]
    names = {name: generations(root, name) for name in RUNS}
    report = {}
    for name, rows in names.items():
        decision = decisions[name]
        stages = {
            "untrained": 0,
            "early": min(rows),
            "middle": decision["budget_map"]["1000000"],
            "selected": decision["budgets"]["2000000"]["selected"]["step"],
            "final": max(rows),
        }
        groups = {}
        for step in sorted(set(stages.values())):
            if step == 0:
                population = state_for(root, name, 0, 0)["neat_population"]
                members = initial_identities(population)
            else:
                ranked = rows[step]["ranked"]
                members = [ranked[0], ranked[(len(ranked) - 1) // 2], ranked[-1]]
            trajectories = [
                materialize(root, name, rows, step, item, seed, initial=not step)
                for item in members
            ]
            groups[str(step)] = {
                "population": trajectories,
                "comparison": world_alignment(
                    [root / item["directory"] / "replay.jsonl" for item in trajectories]
                ),
            }
        report[name] = {
            "stages": stages,
            "groups": groups,
            "mutations": mutation_examples(root, name, rows, seed),
        }
    best_name, best_step, best_episode = max(
        (
            (name, step, row)
            for name, points in validated.items()
            for step, point in points.items()
            for row in point["episodes"]
        ),
        key=lambda record: record[-1]["score"],
    )
    best_row = (
        names[best_name][best_step]["ranked"][0]
        if best_step
        else read(root / best_name / "weights/initial.json")["individual"]
    )
    best = materialize(
        root,
        best_name,
        names[best_name],
        best_step,
        best_row,
        best_episode["environment_seed"],
        initial=not best_step,
    )
    if best["score"] != best_episode["score"] or best["tick"] != best_episode["steps"]:
        raise ValueError("representative high-score replay differs from frozen validation")
    special = {"high_score": best, "decline": decline_example(root, names)}
    for label, row in (
        ("initial", report["NEAT-A"]["groups"]["0"]["population"][0]),
        ("high_score", best),
    ):
        directory = root / row["directory"]
        if not (directory / "png").is_dir():
            verify_replay(directory / "replay.jsonl", frames=directory / "png")
        frames = len(list((directory / "png").glob("*.png")))
        if frames != row["tick"] + 1:
            raise ValueError("native PNG sequence differs from the 60 Hz replay")
        special.setdefault("renders", {})[label] = {
            "directory": (directory / "png").relative_to(root).as_posix(),
            "frames": frames,
            "fps": 60,
        }
    save_json(root / "growth/index.json", {"runs": report, "special": special})
    return report


def ga_references(root, browser):
    baseline = root.parent / "phase4-0"
    result = {}
    for name in ("GA-A", "GA-B", "GA-C"):
        rows = generations(baseline, name)
        decision = read(baseline / "evaluation" / name / "selection.json")
        frozen = {
            row["step"]: row["sha256"]
            for budget in decision["budgets"].values()
            for row in budget.values()
        }
        for step, expected in sorted(frozen.items()):
            weights = weight_path(baseline, name, rows, step)
            if digest_file(weights) != expected:
                raise ValueError("GA baseline checksum changed")
            artifact = root / "controls" / name / f"validation64-{step:07d}.json"
            data = evaluate_model(browser, weights, "validation", 64, artifact, track_dynamics=True)
            prior = read(baseline / "evaluation" / name / artifact.name)
            if [(r["score"], r["steps"], r["reason"]) for r in data["episodes"]] != [
                (r["score"], r["steps"], r["reason"]) for r in prior["episodes"]
            ]:
                raise ValueError("paired GA reference differs from archived evaluation")
        result[name] = len(frozen)
    save_json(root / "controls/complete.json", result)
    return result


def develop_run(root, name, workers):
    if read(root / name / "complete.json")["step"] != 2_000_000:
        raise ValueError("the original NEAT training budget is incomplete")
    path = root / "evaluation" / name
    path.mkdir(parents=True, exist_ok=True)
    with session(path), ChromeBatch(workers) as browser:
        return develop(root, name, browser, suffix=".json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-1"))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 4))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--develop-run", choices=RUNS)
    stage.add_argument("--ga-controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.root
    if args.ga_controls:
        (root / "controls").mkdir(exist_ok=True)
        with session(root / "controls"), ChromeBatch(args.workers) as browser:
            ga_references(root, browser)
        return
    if args.develop_run:
        develop_run(root, args.develop_run, args.workers)
        return
    with session(root):
        if read(root / "trained.json")["total_transitions"] != 6_000_000:
            raise ValueError("main NEAT budgets are incomplete")
        decisions = {name: develop_run(root, name, args.workers) for name in RUNS}
        with ChromeBatch(args.workers) as browser:
            results = {
                name: validate(root, name, browser, decisions[name], suffix=".json")
                for name in RUNS
            }
            if not (root / "controls/complete.json").exists():
                ga_references(root, browser)
        growth(root, decisions, results)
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
