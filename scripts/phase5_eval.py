"""Freeze CNN policies, verify matched controls, and produce image-only diagnostics."""

import argparse
import json
from pathlib import Path

from phase3_2_train import session
from phase5_train import RUNS, configure

from chrome_dino.cnn_replay import record
from chrome_dino.dqn_evaluation import by_step, eval_path, evaluate_model
from chrome_dino.dqn_training import MILESTONES, ChromeBatch, digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.genetic_training import read
from chrome_dino.pixel_env import locked_pixel_env

MAJOR = (0, 100_000, 500_000, 1_000_000)


def merit(row):
    summary = row["summary"]
    return summary["median"], summary["mean"], -row["step"]


def develop(root, name):
    clean = root / name / "complete-1000000.json"
    if read(clean)["updates"] != 247_500:
        raise ValueError("incomplete main CNN budget")
    weights = by_step(root / name)
    if set(weights) != set(MILESTONES):
        raise ValueError("CNN checkpoints do not cover the fourteen original milestones")
    directory = root / "evaluation" / name
    directory.mkdir(parents=True, exist_ok=True)
    with session(directory), ChromeBatch(2, locked_pixel_env) as browser:
        small = [
            evaluate_model(
                browser, weights[s], "development", 8, eval_path(root, name, s, "development", 8)
            )
            for s in MILESTONES
        ]
        candidates = sorted(set(MAJOR) | {max(small, key=merit)["step"]})
        full = [
            evaluate_model(
                browser, weights[s], "development", 32, eval_path(root, name, s, "development", 32)
            )
            for s in candidates
        ]
    selected = max(full, key=merit)["step"]
    result = {
        "development_candidates": candidates,
        "selected_step": selected,
        "selected_sha256": digest_file(weights[selected]),
        "end_step": 1_000_000,
        "end_sha256": digest_file(weights[1_000_000]),
        "final_evaluation_count": 0,
    }
    path = directory / "selection.json"
    if path.exists() and read(path) != result:
        raise ValueError("previously frozen CNN decision differs")
    if not path.exists():
        save_json(path, result)
    return result


def validate(root, decisions):
    output = {}
    with ChromeBatch(2, locked_pixel_env) as browser:
        for name, decision in decisions.items():
            weights = by_step(root / name)
            models = {
                decision[f"{role}_step"]: decision[f"{role}_sha256"] for role in ("selected", "end")
            }
            for step, expected in sorted(models.items()):
                if digest_file(weights[step]) != expected:
                    raise ValueError("frozen CNN checkpoint integrity failure")
                evaluate_model(
                    browser,
                    weights[step],
                    "validation",
                    64,
                    eval_path(root, name, step, "validation", 64),
                )
            output[name] = len(models)
    return output


def controls(root):
    reference = root.parent / "phase3-1"
    path = root / "controls"
    path.mkdir(exist_ok=True)
    completed = path / "complete.json"
    if completed.exists():
        return read(completed)
    results = {}
    with session(path), ChromeBatch(2) as browser:
        for label in "DEF":
            name = f"HDDQN-{label}"
            prior = reference / "evaluation" / name
            decision = read(prior / "selection.json")
            selection = {
                decision[f"{role}_step"]: decision[f"{role}_sha256"] for role in ("selected", "end")
            }
            weights = by_step(reference / name)
            for step, expected in sorted(selection.items()):
                if digest_file(weights[step]) != expected:
                    raise ValueError("archived numeric checkpoint changed")
                file = f"validation64-{step:07d}.json"
                detail = evaluate_model(
                    browser,
                    weights[step],
                    "validation",
                    64,
                    path / name / file,
                    track_dynamics=True,
                )
                previous = read(prior / file)
                if detail["seeds"] != previous["seeds"] or any(
                    tuple(now[key] for key in ("score", "steps", "reason"))
                    != tuple(old[key] for key in ("score", "steps", "reason"))
                    for now, old in zip(detail["episodes"], previous["episodes"], strict=True)
                ):
                    raise ValueError(
                        "frozen HDDQN control no longer reproduces its archived results"
                    )
            results[name] = decision
        save_json(completed, results)
    return results


def growth(root, decisions):
    seed = phase1_seeds()["development"][0]
    summary = {}
    for name, decision in decisions.items():
        weights = by_step(root / name)
        candidates = []
        for step in MILESTONES[2:]:
            evaluation = read(eval_path(root, name, step, "development", 8))
            row = evaluation["episodes"][0]
            if row["environment_seed"] != seed:
                raise ValueError("development replay seed changed")
            candidates.append((row["score"], step))
        stages = {
            "untrained": (0, 0.0),
            "early": (10_000, 1.0),
            "middle": (500_000, 0.0),
            "selected": (decision["selected_step"], 0.0),
            "final": (1_000_000, 0.0),
            "success_exemplar": (max(candidates, key=lambda item: (item[0], -item[1]))[1], 0.0),
            "failure_exemplar": (min(candidates)[1], 0.0),
        }
        runs = {}
        cache = {}
        for label, (step, epsilon) in stages.items():
            if (step, epsilon) not in cache:
                path = root / "growth" / name / (f"{step:07d}" + ("-explore" if epsilon else ""))
                proof = record(path, weights[step], seed, epsilon=epsilon)
                cache[step, epsilon] = {
                    **proof,
                    "directory": path.relative_to(root).as_posix(),
                    "weight": weights[step].relative_to(root).as_posix(),
                    "step": step,
                }
            runs[label] = cache[step, epsilon]
        summary[name] = runs
    save_json(root / "growth/index.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5"))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--develop", choices=RUNS)
    choice.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    configure()
    root = args.root
    if args.controls:
        controls(root)
        return
    if args.develop:
        develop(root, args.develop)
        return
    with session(root):
        if read(root / "trained.json")["transitions"] != 3_000_000:
            raise ValueError("main CNN studies are incomplete")
        decisions = {name: develop(root, name) for name in RUNS}
        evaluated = validate(root, decisions)
        controls(root)
        proof = growth(root, decisions)
        from phase5_diagnostics import examine

        examine(root, proof)
        data = {
            "models": evaluated,
            "validation_episodes": 64 * sum(evaluated.values()),
            "final_evaluation_count": 0,
        }
        save_json(root / "evaluated.json", data)
        print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()
