"""Inspect the immutable Phase 1–5 artifacts and freeze Phase 6 candidates."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from phase4_1_train import prior_snapshot

from chrome_dino import CHROMIUM_ENV_VERSION
from chrome_dino.chromium_observation import OBSERVATION_VERSION
from chrome_dino.cnn import ARCHITECTURE, PARAMETERS
from chrome_dino.config import ExperimentConfig
from chrome_dino.dqn_evaluation import by_step, load_weights
from chrome_dino.dqn_training import digest_file, normalized_manifest
from chrome_dino.evaluation import EXPECTED_BUILD, save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.final_evaluation import COUNT, LIMIT, fingerprint
from chrome_dino.genetic_training import read
from chrome_dino.neat_training import load_model
from chrome_dino.pixel_env import PIXEL_VERSION

BASE = "f6f675a00bf538b4b96159042370e9eb47d0410a"
ARCHIVES = (
    "phase2",
    "phase3",
    "phase3-1",
    "phase3-2",
    "phase3-3",
    "phase4-0",
    "phase4-1",
    "phase5",
)
DOCS = Path("docs/results")
ARCHIVED_MODELS = 2726
RUNS = {
    **{f"DQN-{k}": "phase2" for k in "ABC"},
    **{f"DDQN-{k}": "phase3" for k in "ABC"},
    **{f"{mode}-{k}": "phase3-1" for mode in ("DQN", "DDQN", "HDDQN") for k in "DEF"},
    **{f"G995-{k}": "phase3-2" for k in "DEF"},
    **{f"PER-{k}": "phase3-3" for k in "DEF"},
    **{f"GA-{k}": "phase4-0" for k in "ABC"},
    **{f"NEAT-{k}": "phase4-1" for k in "ABC"},
    **{f"CNN-{k}": "phase5" for k in "DEF"},
}
BASELINES = ("noop", "random", "random_hold", "rule_v1", "rule_v2")
# These video examples were registered from earlier development and validation evidence.
VIDEO = (
    ("DQN-C", "selected", "通常DQNの既出代表"),
    ("DDQN-C", "selected", "初期のDouble DQN対応実験"),
    ("HDDQN-E", "selected", "行動保持型探索の既出代表"),
    ("G995-D", "selected", "割引率比較のD系統"),
    ("PER-E", "selected", "既出検証中央値863.5"),
    ("PER-F", "end", "既出の予算終了モデルで中央値823"),
    ("PER-D", "end", "既出の最高速度・評価上限到達例"),
    ("GA-C", "selected", "固定構造GAの世代別比較"),
    ("NEAT-C", "selected", "可変構造NNの種と構造"),
    ("CNN-D", "selected", "既出検証中央値574の画像方策"),
    ("CNN-E", "end", "予算終了後も未学習水準"),
    ("CNN-F", "selected", "画像方策の成長とその後の低下"),
)


def final_evaluation():
    return {
        "browser": EXPECTED_BUILD,
        "environment_version": CHROMIUM_ENV_VERSION,
        "settings": asdict(ExperimentConfig()),
        "cap": LIMIT,
        "count": COUNT,
        "fps": 60,
        "actions": ["NOOP", "JUMP", "DUCK"],
        "epsilon": 0,
        "hold_during_greedy": False,
    }


def eligible_checkpoint_rows(run, decision):
    if "budgets" in decision:
        for budget, choices in sorted(decision["budgets"].items()):
            for key, frozen in choices.items():
                generation = frozen["generation"]
                filename = f"{generation:05d}" if generation >= 0 else "initial"
                suffix = ".pt" if run.name.startswith("GA-") else ".json"
                yield (
                    int(budget),
                    "end" if key == "last_complete" else key,
                    frozen,
                    run / "weights" / (filename + suffix),
                )
    else:
        paths = by_step(run)
        for role in ("selected", "end"):
            step = decision[f"{role}_step"]
            yield (
                1_000_000,
                role,
                {"step": step, "generation": None, "sha256": decision[f"{role}_sha256"]},
                paths[step],
            )


def run_cost(run, trained, inventory, manifest):
    resources = next(
        (
            read(run / name)
            for name in ("resources-1000000.json", "resources.json")
            if (run / name).exists()
        ),
        {},
    )
    memory = resources.get("resources", {})
    rss = memory.get("process_tree_rss_mib", memory.get("tree_rss_mib", {})).get("max")
    seconds = resources.get("seconds_including_final_save") or trained["seconds"]
    weights = [r["bytes"] for r in inventory if "/weights/" in r["path"]]
    checkpoints = [r["bytes"] for r in inventory if "/full/" in r["path"]]
    return {
        "training_transitions": trained["step"],
        "updates": trained.get("updates"),
        "seconds": seconds,
        "steps_per_s": trained["step"] / seconds,
        "seconds_per_million": seconds * 1_000_000 / trained["step"],
        "training_device": manifest.get("device", "cpu"),
        "training_workers": manifest.get("workers", manifest.get("dqn", {}).get("environments")),
        "individual_evaluations": trained.get("done_individuals"),
        "complete_generations": trained.get("complete_generations"),
        "peak_rss_mib": rss,
        "peak_vram_allocated_mib": resources.get("cuda_peak_mib"),
        "model_files_bytes": sum(weights),
        "full_checkpoint_bytes": sum(checkpoints),
        "max_full_checkpoint_bytes": max(checkpoints, default=None),
        "run_files_bytes": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
    }


def candidates(root):
    sources = root.parent
    inventory = read(root / "archive-inventory.json")
    historical = {entry["path"]: entry for entry in inventory}
    results = []
    for name, phase in RUNS.items():
        family = name.split("-")[0]
        home = sources / phase
        run = home / name
        decision_file = home / "evaluation" / name / "selection.json"
        choice = read(decision_file)
        training = read(
            run / ("complete.json" if family in ("GA", "NEAT") else "complete-1000000.json")
        )
        manifest = normalized_manifest(read(run / "manifest.json"))
        reference = f"{phase}/{name}/"
        if choice.get("final_evaluation_count", 0) or manifest["browser"] != EXPECTED_BUILD:
            raise ValueError(f"bad historical freeze or browser build for {name}")
        if family in ("GA", "NEAT"):
            valid = training["step"] == 2_000_000 and training["complete_generations"] > 0
        else:
            valid = training["step"] == 1_000_000 and training["updates"] == 247_500
        expected_observation = PIXEL_VERSION if family == "CNN" else OBSERVATION_VERSION
        if not valid or manifest["observation"] != expected_observation:
            raise ValueError(f"wrong budget or observation for {name}")
        cost = run_cost(
            run, training, [row for row in inventory if row["path"].startswith(reference)], manifest
        )
        for budget, role, frozen, path in eligible_checkpoint_rows(run, choice):
            relative = path.relative_to(sources).as_posix()
            if historical[relative]["sha256"] != frozen["sha256"]:
                raise ValueError(f"archived selection digest differs for {relative}")
            model, record = (load_model if family == "NEAT" else load_weights)(path)
            if (
                record["step"] != frozen["step"]
                or normalized_manifest(record["manifest"]) != manifest
            ):
                raise ValueError(f"loaded model differs from the recorded run: {relative}")
            if family == "CNN":
                structure = {"type": ARCHITECTURE, "parameters": PARAMETERS, "outputs": 3}
            elif family == "NEAT":
                if record["generation"] != frozen["generation"]:
                    raise ValueError("frozen NEAT generation differs")
                structure = {"type": "neat-feed-forward", **record["individual"]["structure"]}
                structure["parameters"] = len(record["graph"]["nodes"]) + len(
                    record["graph"]["connections"]
                )
            else:
                if family == "GA" and record["generation"] != frozen["generation"]:
                    raise ValueError("frozen GA generation differs")
                structure = {
                    "type": "27-64-64-3",
                    "parameters": 6147,
                    "evaluated_connections": 6016,
                }
            group = family.lower() if family in ("CNN", "GA", "NEAT") else "mlp"
            archived = home / "evaluation" / name
            estimate_path = archived / f"validation64-{frozen['step']:07d}.json"
            prior = read(estimate_path) if estimate_path.is_file() else None
            if prior is not None and (
                prior["seeds"] != phase1_seeds()["validation"]
                or prior["weights_sha256"] != frozen["sha256"]
            ):
                raise ValueError("prior validation provenance differs")
            results.append(
                {
                    "id": f"{name}/{budget}/{role}",
                    "name": name,
                    "family": family,
                    "budget": budget,
                    "role": role,
                    "path": relative,
                    **frozen,
                    "path_bytes": path.stat().st_size,
                    "observation": expected_observation,
                    "group": group,
                    "structure": structure,
                    "cost": cost,
                    "evaluation": final_evaluation(),
                    "configuration": manifest.get(
                        "dqn", manifest.get("ga", manifest.get("experiment_config"))
                    ),
                    "selection_file": decision_file.relative_to(sources).as_posix(),
                    "selection_sha256": digest_file(decision_file),
                    "selection_basis": "archived development32 median/mean/earlier"
                    if role == "selected"
                    else (
                        "last fully evaluated generation at or below budget"
                        if frozen["generation"] is not None
                        else "fixed terminal training step"
                    ),
                    "prior_validation": {k: prior["summary"][k] for k in ("median", "mean_steps")}
                    if prior
                    else None,
                }
            )
            del model
    base = sources / "phase1-eval"
    frozen = read(base / "frozen.json")
    seed_manifest = frozen["seed_manifest"]
    if frozen["browser"] != EXPECTED_BUILD or set(frozen["agents"]) != set(BASELINES):
        raise ValueError("archived baseline experiment does not match the pinned protocol")
    if (
        frozen["settings"] != final_evaluation()["settings"]
        or seed_manifest["phase1"] != phase1_seeds()
        or seed_manifest["final_count"] != COUNT
    ):
        raise ValueError("incompatible baseline reward, cap or seed protocol")
    for name in BASELINES:
        spec = frozen["agents"][name]
        previous = read(DOCS / "phase1/validation.json")["agents"][name]
        results.append(
            {
                "id": f"baseline/{name}",
                "name": name,
                "family": name,
                "budget": 0,
                "role": "baseline",
                "path": None,
                "sha256": fingerprint(
                    {"spec": spec, "source": digest_file(Path("src/chrome_dino/agents.py"))}
                ),
                "step": None,
                "generation": None,
                "path_bytes": None,
                "observation": OBSERVATION_VERSION,
                "group": "baseline",
                "structure": None,
                "cost": None,
                "evaluation": final_evaluation(),
                "configuration": spec,
                "selection_file": "phase1-eval/frozen.json",
                "selection_sha256": digest_file(base / "frozen.json"),
                "selection_basis": "archived Phase 1 agent version and settings",
                "prior_validation": {k: previous[k] for k in ("median", "mean_steps")},
            }
        )
    if (
        len(RUNS) != 30
        or len(results) != 77
        or sum(
            next(c["cost"]["training_transitions"] for c in results if c["name"] == name)
            for name in RUNS
        )
        != 36_000_000
        or sum(
            next(c["cost"]["updates"] or 0 for c in results if c["name"] == name) for name in RUNS
        )
        != 5_940_000
    ):
        raise ValueError("archived roster or main research budgets are incomplete")
    if any(
        read(sources / phase / "training-seeds.json")["final_commitment"]
        != seed_manifest["final_commitment"]
        for phase in ARCHIVES
    ):
        raise ValueError("historical holdout commitments differ")
    for phase, key in (
        ("phase4-0", "final_episodes"),
        ("phase4-1", "final_episodes"),
        ("phase5", "final_evaluation_count"),
    ):
        data = read(sources / phase / "evaluated.json")
        if data[key] != 0:
            raise ValueError("a Phase 4–5 record indicates earlier use of the holdout")
    if any(list((sources / phase / "evaluation").glob("*/final128-*.json")) for phase in ARCHIVES):
        raise ValueError("an archived final128 result already exists")
    return results, seed_manifest["final_commitment"]


def video_candidates(records):
    by_id = {r["id"]: r for r in records}
    rows = []
    for name, role, reason in VIDEO:
        budget = 2_000_000 if name.startswith(("GA-", "NEAT-")) else 1_000_000
        record = by_id[f"{name}/{budget}/{role}"]
        rows.append(
            {
                **{
                    k: record[k]
                    for k in (
                        "id",
                        "name",
                        "role",
                        "budget",
                        "path",
                        "sha256",
                        "step",
                        "generation",
                    )
                },
                "reason": reason,
            }
        )
    return rows


def archive_inventory(root, docs=DOCS):
    records = []
    for phase in ARCHIVES:
        payload = read(docs / phase / "checkpoints.json")
        rows = (
            payload
            if isinstance(payload, list)
            else [r for group in payload.values() for r in group]
        )
        for row in rows:
            relative = Path(phase) / row.get("file", row.get("path"))
            path = root.parent / relative
            if path.stat().st_size != row["bytes"] or digest_file(path) != row["sha256"]:
                raise ValueError(f"archive checkpoint failed SHA-256 or size: {relative}")
            records.append(
                {"path": relative.as_posix(), "bytes": row["bytes"], "sha256": row["sha256"]}
            )
    if len(records) != ARCHIVED_MODELS or len({r["path"] for r in records}) != ARCHIVED_MODELS:
        raise ValueError("historical checkpoint inventory does not cover 2,726 unique files")
    return records


def audit(root, *, preflight):
    file = root / "archive-before.json"
    if preflight and not file.exists():
        save_json(file, prior_snapshot(root))
    before = read(file)
    checkpoints = archive_inventory(root)
    if prior_snapshot(root) != before:
        raise ValueError("prior output paths, sizes or modification times have changed")
    result = {
        "checkpoint_count": len(checkpoints),
        "checkpoint_bytes": sum(r["bytes"] for r in checkpoints),
        "phases": dict(Counter(r["path"].split("/")[0] for r in checkpoints)),
        "archived_files": len(before),
        "archived_bytes": sum(item[0] for item in before.values()),
        "archive_snapshot_sha256": digest_file(file),
    }
    if preflight:
        save_json(root / "archive-inventory.json", checkpoints)
        save_json(root / "archive-preflight.json", result)
    elif result != read(root / "archive-preflight.json"):
        raise ValueError("archive audit differs from the preflight")
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("stage", choices=("before", "after"))
    args = parser.parse_args()
    audit(args.root, preflight=args.stage == "before")
