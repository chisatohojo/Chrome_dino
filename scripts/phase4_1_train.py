"""Allocate paired courses, benchmark, and run the three NEAT lineages."""

import argparse
import json
import random
from itertools import chain, count
from pathlib import Path
from statistics import median
from time import perf_counter

import neat
import numpy as np
import psutil
import torch
from phase3_2_train import session
from phase3_train import resource_samples
from phase4_0_train import ARCHIVES, resources

from chrome_dino.chromium_browser import chrome_seed
from chrome_dino.dqn_training import digest_state
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, prepare_vault
from chrome_dino.genetic_training import read
from chrome_dino.neat_training import RUNS, Experiment, train
from chrome_dino.neuroevolution import NeatPolicy, advance_population, config_from, isolated_random

SMOKE = Experiment(population=8, max_steps=250, budget=11_127, interval=700)
BENCHMARK = Experiment(max_steps=125, budget=8_403, interval=25_000)


def prior_snapshot(root):
    return {
        file.relative_to(root.parent).as_posix(): [entry.st_size, entry.st_mtime_ns]
        for path in root.parent.iterdir()
        if path.name != root.name
        for file in (path.rglob("*") if path.is_dir() else (path,))
        if file.is_file() and (entry := file.stat())
    }


def allocate(ga_runs, reserved):
    protected = set(reserved)
    ga_courses = [
        seed for spec in ga_runs.values() for course in spec["courses"] for seed in course
    ]
    check_distinct(chain(protected, ga_courses))
    effective = set(map(chrome_seed, chain(protected, ga_courses)))
    result = {
        name: {
            "courses": ga_runs[name.replace("NEAT-", "GA-")]["courses"],
            "neat": derive(f"phase4-1/{name}/neat", 0),
        }
        for name in RUNS
    }
    for name, spec in (("smoke", SMOKE), ("benchmark", BENCHMARK)):
        courses = []
        total = spec.courses * (spec.budget // (spec.population * spec.courses) + 1)
        for index in count():
            seed = derive(f"phase4-1/{name}/course", index)
            mapped = chrome_seed(seed)
            if mapped not in effective:
                effective.add(mapped)
                courses.append(seed)
            if len(courses) == total:
                break
        result[name] = {
            "neat": derive(f"phase4-1/{name}/neat", 0),
            "courses": [courses[i : i + spec.courses] for i in range(0, total, spec.courses)],
        }
    return result


def prepare(root, vault):
    if vault is None or not vault.is_file():
        raise ValueError("Phase 1 original seed vault is required for course isolation")
    prior = [read(root.parent / phase / "training-seeds.json") for phase in (*ARCHIVES, "phase4-0")]
    public = prepare_vault(vault)
    if any(old["final_commitment"] != public["final_commitment"] for old in prior):
        raise ValueError("final seed vault commitment differs from archived experiments")
    reserved = set(
        chain(
            read(vault)["final"],
            *public["phase1"].values(),
            *(run["environment"] for old in prior[:-1] for run in old["runs"].values()),
        )
    )
    seeds = allocate(prior[-1]["runs"], reserved)
    save_json(
        root / "training-seeds.json",
        {
            "source": "phase4-0 generation-aligned course allocations",
            "final_commitment": public["final_commitment"],
            "reserved_count": len(reserved),
            "runs": seeds,
        },
    )


def microbenchmark(neat_path, panel):
    config = config_from(neat_path, 32)
    with isolated_random(random.Random(4801).getstate()):
        population = neat.Population(config)
        calls = 1024
        inference, construction, replacement = [], [], []
        for _ in range(5):
            genome = next(iter(population.population.values()))
            started = perf_counter()
            models = [NeatPolicy(genome, config) for _ in range(128)]
            construction.append((perf_counter() - started) * 1e6 / len(models))
            started = perf_counter()
            for i in range(calls):
                models[0].act(panel[i % len(panel)])
            inference.append((perf_counter() - started) * 1e6 / calls)
            for i, individual in enumerate(population.population.values()):
                individual.fitness = float(i)
            started = perf_counter()
            advance_population(population)
            replacement.append((perf_counter() - started) * 1000)
    return {
        key: {"trials": values, "median": median(values)}
        for key, values in (
            ("inference_us", inference),
            ("construction_us", construction),
            ("reproduction_ms", replacement),
        )
    }


def benchmark(root, config, panel, seeds):
    path = root / "performance.json"
    if path.exists():
        return read(path)
    runs = {}
    for workers in (1, 2, 4):
        runs[workers] = []
        for trial in range(3):
            target = root / "benchmark" / f"{workers}-{trial}"
            report = target / "resources.json"
            if not report.exists():
                if psutil.virtual_memory().available < (2000 + 225 * workers) * 1024**2:
                    raise OSError("not enough available RAM for the Chrome benchmark")
                with resource_samples() as samples:
                    outcome = train(target, "benchmark", BENCHMARK, config, seeds, workers, panel)
                save_json(
                    report,
                    {
                        "result": outcome,
                        "steps_per_second": outcome["step"] / outcome["seconds"],
                        "samples": len(samples),
                        "resources": resources(samples),
                    },
                )
            runs[workers].append(read(report))
    throughput = {n: median(r["steps_per_second"] for r in trials) for n, trials in runs.items()}
    selected = max(throughput, key=throughput.get)
    result = {
        "micro": microbenchmark(config, panel),
        "chrome_trials": runs,
        "median_throughput": throughput,
        "selected_workers": selected,
    }
    save_json(path, result)
    return result


def smoke(root, config, panel, seeds):
    path = root / "smoke.json"
    if path.exists():
        return read(path)
    direct, resumed = root / "smoke-direct", root / "smoke-resume"
    train(direct, "smoke", SMOKE, config, seeds, 2, panel)
    if not (resumed / "latest.json").exists():
        train(resumed, "smoke", SMOKE, config, seeds, 2, panel, pause_after=605)
    outcome = train(resumed, "smoke", SMOKE, config, seeds, 2, panel)
    generation_reports = [
        [read(p) for p in sorted((run / "generations").glob("*.json"))] for run in (direct, resumed)
    ]
    left, right = generation_reports
    final = [
        torch.load(run / read(run / "latest.json")["path"], weights_only=True, map_location="cpu")
        for run in (direct, resumed)
    ]
    if (
        left != right
        or len(right) < 2
        or not outcome["restore_steps"]
        or final[0]["neat_population"] != final[1]["neat_population"]
        or final[0]["active"] != final[1]["active"]
    ):
        raise RuntimeError(
            "official NEAT smoke did not restore identical evolution and game inputs"
        )
    changes = sum(
        len(member.get("mutation", {}).get("nodes_added", []))
        for row in right
        for member in row["ranked"]
    )
    if not changes:
        raise RuntimeError("official NEAT smoke did not exercise node addition")
    from chrome_dino.evaluation_seeds import phase1_seeds
    from chrome_dino.neat_replay import record

    weights = resumed / "weights" / f"{len(right) - 1:05d}.json"
    evidence = root / "smoke-evidence"
    proof = record(evidence, weights, phase1_seeds()["development"][0])
    result = {
        "result": outcome,
        "genome_trace_sha256": digest_state(right),
        "node_add_records": changes,
        "verified_replay": proof,
    }
    save_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-1"))
    parser.add_argument("--vault", type=Path)
    parser.add_argument("--experiment", type=Path, default=Path("configs/phase4_1.toml"))
    parser.add_argument("--neat", type=Path, default=Path("configs/neat.cfg"))
    parser.add_argument("command", choices=("prepare", "benchmark", "smoke", "train", "all"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.root
    spec = Experiment.load(args.experiment)
    if spec != Experiment():
        raise ValueError("Phase 4.1 requires the original fixed transition protocol")
    with session(root):
        snapshot = root / "archive-before.json"
        if not snapshot.exists():
            save_json(snapshot, prior_snapshot(root))
        allocation = root / "training-seeds.json"
        if not allocation.exists():
            prepare(root, args.vault)
        if args.command == "prepare":
            return
        plan = read(allocation)["runs"]
        panel = np.asarray(read(root.parent / "phase4-0/diagnostic-panel.json"), dtype=np.float32)
        performance = benchmark(root, args.neat, panel, plan["benchmark"])
        if args.command == "benchmark":
            return
        smoke(root, args.neat, panel, plan["smoke"])
        if args.command == "smoke":
            return
        workers = performance["selected_workers"]
        results = {}
        for name in RUNS:
            print(json.dumps({"event": "start_or_resume", "run": name}), flush=True)
            with resource_samples() as samples:
                results[name] = train(
                    root / name, name, spec, args.neat, plan[name], workers, panel
                )
            report = root / name / "resources.json"
            if not report.exists():
                save_json(report, {"samples": len(samples), "resources": resources(samples)})
            print(json.dumps({"event": "complete", "run": name, **results[name]}), flush=True)
        save_json(
            root / "trained.json",
            {"runs": results, "total_transitions": sum(r["step"] for r in results.values())},
        )


if __name__ == "__main__":
    main()
