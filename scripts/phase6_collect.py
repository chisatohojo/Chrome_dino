"""Assemble frozen Phase 6 metrics from completed episode receipts."""

import csv
import io
import json
import sqlite3
from collections import defaultdict
from shutil import copyfile
from statistics import mean, median, stdev

import torch
from phase6_archive import RUNS
from phase6_materials import video_assets

from chrome_dino.ddqn_diagnostics import stability
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.final_evaluation import (
    COUNT,
    bootstrap_indices,
    course_id,
    paired,
    policy_rows,
    summarize,
)
from chrome_dino.genetic_training import read


def csv_file(path, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, output.getvalue())


def read_final(root, frozen):
    expected = read(root / "evaluated.json")
    if expected["freeze_sha256"] != digest_file(root / "frozen.json"):
        raise ValueError("completed ledger belongs to another freeze")
    if expected["episodes"] != frozen["estimate"]["episodes"] or expected["final_count"] != COUNT:
        raise ValueError("completed ledger does not cover the frozen holdout")
    uri = (root / "episodes.sqlite3").resolve().as_uri() + "?mode=ro"
    rows = {}
    with sqlite3.connect(uri, uri=True) as db:
        if db.execute("SELECT digest FROM freeze").fetchall() != [(expected["freeze_sha256"],)]:
            raise ValueError("unexpected episode ledger freeze")
        for row in frozen["candidates"]:
            key = row["policy"]
            if key in rows:
                continue
            data = policy_rows(db, key)
            if [item["course"] for item in data] != [course_id(i) for i in range(COUNT)]:
                raise ValueError(f"incomplete holdout courses for {row['id']}")
            rows[key] = data
        if db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] != COUNT * len(rows):
            raise ValueError("ledger contains results outside the freeze")
    return rows


def elapsed(root):
    groups = defaultdict(lambda: {"seconds": 0.0, "transitions": 0})
    path = root / "evaluation-segments.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    row = json.loads(line)
                    for key in ("seconds", "transitions"):
                        groups[row["policy"]][key] += row[key]
    return dict(groups)


def reconcile_timing(logged, summaries):
    if logged.keys() - summaries.keys():
        raise ValueError("timing receipts contain a policy outside the freeze")
    result = {}
    for key, summary in summaries.items():
        receipt = logged.get(key, {"seconds": None, "transitions": 0})
        missing = summary["steps"] - receipt["transitions"]
        if missing < 0:
            raise ValueError("timing receipts count more transitions than the episode ledger")
        result[key] = {**receipt, "transitions_without_timing": missing}
    return result


def evolutionary_budget(root, name, budget, endpoint):
    run = root.parent / RUNS[name] / name
    if budget == 2_000_000:
        trained = read(run / "complete.json")
        return {
            "recorded_step": trained["step"],
            "seconds": trained["seconds"],
            "complete_generations": trained["complete_generations"],
            "individual_evaluations": trained["done_individuals"],
        }
    prefix = f"{endpoint['step']:07d}-generation"
    path = next(iter(sorted((run / "full").glob(f"{prefix}*.pt"))), None)
    if path is None:
        return {
            "recorded_step": None,
            "seconds": None,
            "complete_generations": None,
            "individual_evaluations": None,
        }
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    keys = ("step", "generation")
    if tuple(data[k] for k in keys) != tuple(endpoint[k] for k in keys):
        raise ValueError("historical generation timing and frozen endpoint differ")
    return {
        "recorded_step": data["step"],
        "seconds": data["seconds"],
        "complete_generations": data["complete_generations"],
        "individual_evaluations": data["done_individuals"],
    }


def archive_context(root, candidates, summaries):
    portfolio, curves, evolution = {}, {}, {}
    for name, phase in RUNS.items():
        directory = root.parent / phase
        evaluation = directory / "evaluation" / name
        curves[name] = {}
        for count in (8, 32):
            series = []
            for path in sorted(evaluation.glob(f"development{count}-*.json")):
                val = read(path)
                if val["split"] != "development" or len(val["seeds"]) != count:
                    raise ValueError("archived curve is outside the public development protocol")
                series.append(
                    {
                        "step": val["step"],
                        "median": val["summary"]["median"],
                        "mean": val["summary"]["mean"],
                        "iqr": val["summary"]["iqr"],
                    }
                )
            if not series:
                raise ValueError(f"missing development{count} data for {name}")
            curves[name][str(count)] = sorted(series, key=lambda x: x["step"])
        budgets = sorted({bud for key, bud, _ in candidates if key == name})
        for budget in budgets:
            chosen, end = (candidates[name, budget, role] for role in ("selected", "end"))
            selected_score, end_score = (
                summaries[row["policy"]]["median"] for row in (chosen, end)
            )
            points = [p for p in curves[name]["8"] if p["step"] <= end["step"]]
            if points[-1]["step"] != end["step"]:
                raise ValueError(f"missing development8 curve endpoint for {name}")
            stats = stability(
                [{"step": p["step"], "summary": p} for p in points], selected_score, end_score
            )
            timing = (
                evolutionary_budget(root, name, budget, end)
                if end["generation"] is not None
                else {
                    "recorded_step": budget,
                    "seconds": end["cost"]["seconds"],
                    "complete_generations": None,
                    "individual_evaluations": None,
                }
            )
            portfolio[f"{name}/{budget}"] = {
                "family": end["family"],
                "name": name,
                "budget": budget,
                **stats,
                "budget_timing": timing,
                "threshold_first_saved_step": {
                    str(threshold): next(
                        (p["step"] for p in points if p["median"] >= threshold), None
                    )
                    for threshold in (42, 75, 100, 500, 1000, 2000, 3000)
                },
            }
        if name.startswith(("GA-", "NEAT-")):
            generations = []
            for path in sorted((directory / name / "generations").glob("*.json")):
                row = read(path)
                champion = row["ranked"][0]
                generations.append(
                    {
                        "step": row["step"],
                        "generation": row["generation"],
                        "fitness": row["fitness"],
                        "action_disagreement": row["diversity"]["action_disagreement"],
                        "diversity": row["diversity"],
                        "species_count": len(row["species"]) if "species" in row else None,
                        "structure": champion.get("structure"),
                    }
                )
            evolution[name] = generations
    return portfolio, curves, evolution


def family_results(candidates, summaries):
    groups = defaultdict(list)
    for c in candidates:
        summary = summaries[c["policy"]]
        groups[c["family"], c["budget"], c["role"]].append((c["name"], summary))
    result = []
    for (family, budget, role), items in groups.items():
        values = [summary["median"] for _, summary in items]
        result.append(
            {
                "family": family,
                "budget": budget,
                "role": role,
                "lineages": len(items),
                "lineage_medians": {name: summary["median"] for name, summary in items},
                "median_of_lineage_medians": median(values),
                "mean_of_lineage_medians": mean(values),
                "lineage_median_std": stdev(values) if len(values) > 1 else None,
                "min_lineage_median": min(values),
                "max_lineage_median": max(values),
                "mean_of_lineage_mean_survival_s": mean(
                    item["mean_survival_s"] for _, item in items
                ),
                "lineages_above_random_reference": sum(value > 42 for value in values),
                "lineages_at_or_below_random_reference": sum(value <= 42 for value in values),
                "lineages_at_500": sum(value >= 500 for value in values),
            }
        )
    return result


def paired_results(frozen, candidates, rows):
    indices = bootstrap_indices()
    output = []
    for item in frozen["primary_pairs"]:
        for budget in item["budgets"]:
            for lineage in item["lineages"]:
                for role in item["roles"]:
                    left, right = (
                        candidates[f"{item[name]}-{lineage}", budget, role]
                        for name in ("left", "right")
                    )
                    output.append(
                        {
                            "left": left["id"],
                            "right": right["id"],
                            "family_pair": [item["left"], item["right"]],
                            "budget": budget,
                            "role": role,
                            "lineage": lineage,
                            **paired(rows[left["policy"]], rows[right["policy"]], indices),
                        }
                    )
    return output


def nondominated(points):
    return [
        item["id"]
        for item in points
        if not any(
            b["cost"] <= item["cost"]
            and b["score"] >= item["score"]
            and (b["cost"] < item["cost"] or b["score"] > item["score"])
            for b in points
        )
    ]


def pareto(records, summaries, context, performance):
    results = {}
    for cost in ("seconds", "model_bytes", "inference_us"):
        values = []
        for c in records:
            if c["role"] != "selected" or c["budget"] != 1_000_000:
                continue
            timing = context[f"{c['name']}/{c['budget']}"]["budget_timing"]
            if cost == "seconds":
                x = timing["seconds"]
            elif cost == "model_bytes":
                x = c["path_bytes"]
            else:
                x = performance["chosen"][c["group"]]["inference_us_per_action"]
            if x is not None:
                values.append(
                    {
                        "id": c["id"],
                        "family": c["family"],
                        "score": summaries[c["policy"]]["median"],
                        "cost": x,
                    }
                )
        results[cost] = {"front": nondominated(values), "points": values}
    return results


def collect(root, docs, frozen):
    rows = read_final(root, frozen)
    records = frozen["candidates"]
    candidates = {
        (r["name"], r["budget"], r["role"]): r for r in records if r["role"] != "baseline"
    }
    summaries = {key: summarize(value) for key, value in rows.items()}
    context, curves, evolution = archive_context(root, candidates, summaries)
    paired_data = paired_results(frozen, candidates, rows)
    families = family_results(records, summaries)
    timing = reconcile_timing(elapsed(root), summaries)
    benchmark = read(root / "benchmark.json")
    recorded_transitions = sum(s["steps"] for s in summaries.values())
    assets = video_assets(root, frozen)
    metrics = {
        "freeze_sha256": digest_file(root / "frozen.json"),
        "evaluation": {
            **read(root / "evaluated.json"),
            "transitions": recorded_transitions,
            "policy_seconds": sum(r["seconds"] or 0 for r in timing.values()),
            "transitions_without_timing": sum(
                r["transitions_without_timing"] for r in timing.values()
            ),
        },
        "policies": summaries,
        "families": families,
        "lineages": context,
        "timing": timing,
        "pareto": pareto(records, summaries, context, benchmark),
        "media": {
            "registered": len(assets["registered_candidates"]),
            "assets": len(assets["assets"]),
        },
    }
    save_json(docs / "metrics.json", metrics)
    save_json(docs / "paired.json", paired_data)
    save_json(docs / "learning.json", {"development": curves, "evolution": evolution})
    save_json(docs / "video-assets.json", assets)
    copyfile(root / "frozen.json", docs / "frozen.json")
    for name in ("freeze-receipt", "benchmark"):
        save_json(docs / f"{name}.json", read(root / f"{name}.json"))
    csv_rows = [
        {
            "policy": policy,
            "course": row["course"],
            "score": row["score"],
            "steps": row["steps"],
            "reason": row["reason"],
            "reward": row["reward"],
            "passed": row["passed"],
            "night_ticks": row["light_ticks"][1],
            "speed_8_5_ticks": sum(row["speed_ticks"][2:]),
            "maximum_speed": row["reached_maximum_speed"],
        }
        for policy, entries in rows.items()
        for row in entries
    ]
    csv_file(docs / "scores.csv", csv_rows)
    return metrics, rows, paired_data, curves, evolution, assets
