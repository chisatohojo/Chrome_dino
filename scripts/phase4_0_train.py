"""Prepare, benchmark, and run the fixed-topology genetic experiment."""

import argparse
import json
from itertools import chain, count
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from phase3_2_train import session
from phase3_train import resource_samples

from chrome_dino.chromium_browser import chrome_seed
from chrome_dino.chromium_observation import OBSERVATION_HIGH, OBSERVATION_LOW
from chrome_dino.dqn import QNetwork
from chrome_dino.dqn_evaluation import record_network
from chrome_dino.dqn_training import digest_state
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault
from chrome_dino.genetic import GeneticConfig, GeneticPolicy, randomized, torch_weights
from chrome_dino.genetic_training import RUNS, read, train

ARCHIVES = ("phase2", "phase3", "phase3-1", "phase3-2", "phase3-3")
SMALL = GeneticConfig(
    population=4,
    elite=1,
    parents=2,
    offspring=2,
    immigrants=1,
    max_steps=125,
    budget=4103,
    interval=500,
)


def allocate(config, occupied):
    check_distinct(occupied)
    mapped = {chrome_seed(seed) for seed in occupied}
    runs = {}
    for name in (*RUNS, "smoke", "benchmark"):
        spec = config if name in RUNS else SMALL
        # Even if every episode took exactly one step, the last partial generation has seeds.
        reserve = spec.courses * (spec.budget // (spec.population * spec.courses) + 1)
        course_seeds = []
        for index in count():
            seed = derive(f"phase4-0/{name}/course", index)
            effective = chrome_seed(seed)
            if effective not in mapped:
                mapped.add(effective)
                course_seeds.append(seed)
            if len(course_seeds) == reserve:
                break
        runs[name] = {
            key: derive(f"phase4-0/{name}/{key}", 0)
            for key in ("initial", "parents", "mutation", "immigrants")
        }
        runs[name]["courses"] = [
            course_seeds[i : i + spec.courses] for i in range(0, reserve, spec.courses)
        ]
    check_distinct(
        chain(occupied, *(chain.from_iterable(spec["courses"]) for spec in runs.values()))
    )
    return runs


def prepare(root, config, vault):
    if not vault.is_file():
        raise ValueError("original seed vault is required")
    public = prepare_vault(vault)
    prior = [read(root.parent / name / "training-seeds.json") for name in ARCHIVES]
    if any(data["final_commitment"] != public["final_commitment"] for data in prior):
        raise ValueError("seed vault differs from prior runs")
    occupied = set(
        chain(
            read(vault)["final"],
            *public["phase1"].values(),
            *(run["environment"] for data in prior for run in data["runs"].values()),
        )
    )
    path = root / "training-seeds.json"
    plan = {
        "final_commitment": public["final_commitment"],
        "reserved_count": len(occupied),
        "runs": allocate(config, occupied),
    }
    if path.is_file() and read(path) != plan:
        raise ValueError("existing course allocation changed")
    if not path.is_file():
        save_json(path, plan)
    path = root / "diagnostic-panel.json"
    panel = (
        np.random.default_rng(derive("phase4-0/diagnostic/panel", 0))
        .uniform(
            OBSERVATION_LOW,
            OBSERVATION_HIGH,
            (24, 27),
        )
        .astype(np.float32)
    )
    if not path.is_file():
        save_json(path, panel.tolist())


def microbenchmark(panel):
    genome = randomized(319)
    numpy = GeneticPolicy(genome)
    pytorch = QNetwork()
    pytorch.load_state_dict(torch_weights(genome))
    pytorch.eval()
    tensors = [torch.from_numpy(row) for row in panel]
    calls = 5000
    with torch.inference_mode():
        expected = np.stack([pytorch(obs).numpy() for obs in tensors])
        result = np.stack([numpy.forward(obs)[-1] for obs in panel])
        times = {}
        for name, operation, values in (
            ("numpy", numpy.forward, panel),
            ("torch", pytorch, tensors),
        ):
            trials = []
            for _ in range(5):
                start = perf_counter()
                for tick in range(calls):
                    operation(values[tick % len(values)])
                trials.append((perf_counter() - start) * 1e6 / calls)
            times[name] = {"us_trials": trials, "median_us": median(trials)}
    return {
        "timings": times,
        "max_abs_output_difference": float(np.abs(expected - result).max()),
        "action_mismatches": int(np.count_nonzero(expected.argmax(1) != result.argmax(1))),
        "observations": len(panel),
    }


def resources(rows):
    return (
        {
            key: {"median": median(values), "min": min(values), "max": max(values)}
            for key, values in zip(
                ("system_cpu_pct", "process_tree_rss_mib", "system_available_mib"),
                zip(*rows),
                strict=True,
            )
        }
        if rows
        else {}
    )


def benchmark(root, plan, panel):
    path = root / "performance.json"
    if path.is_file():
        return read(path)
    micro = microbenchmark(panel)
    if micro["action_mismatches"] or micro["max_abs_output_difference"] > 1e-5:
        raise ValueError("CPU inference disagrees")
    trials = {}
    for workers in (1, 2, 4):
        trials[workers] = []
        for trial in range(3):
            run = root / "benchmark" / f"{workers}-{trial}"
            report = run / "resources.json"
            if report.is_file():
                trials[workers].append(read(report))
                continue
            if psutil.virtual_memory().available < (2700 + 225 * workers) * 1024**2:
                raise OSError("system RAM is too low for the requested Chrome benchmark")
            with resource_samples() as samples:
                result = train(run, "benchmark", SMALL, plan["benchmark"], workers, panel)
            row = {
                "steps_per_second": result["step"] / result["seconds"],
                "result": result,
                "samples": len(samples),
                "resources": resources(samples),
            }
            save_json(report, row)
            trials[workers].append(row)
    throughput = {
        workers: median(r["steps_per_second"] for r in rows) for workers, rows in trials.items()
    }
    workers = max(throughput, key=throughput.get)
    report = {
        "inference": micro,
        "chrome_trials": trials,
        "median_throughput": throughput,
        "selected_workers": workers,
    }
    save_json(path, report)
    return report


def smoke(root, plan, panel, workers):
    report = root / "smoke.json"
    if report.is_file():
        return
    spec = plan["smoke"]
    direct = root / "smoke-direct"
    resumed = root / "smoke-resume"
    train(direct, "smoke", SMALL, spec, 1, panel)
    if not (resumed / "latest.json").is_file():
        train(resumed, "smoke", SMALL, spec, workers, panel, pause_after=550)
    train(resumed, "smoke", SMALL, spec, workers, panel)
    left = [read(path) for path in sorted((direct / "generations").glob("*.json"))]
    right = [read(path) for path in sorted((resumed / "generations").glob("*.json"))]
    mutations = (
        [row for row in right[1]["ranked"] if row["origin"] == "mutation"] if len(right) > 1 else []
    )
    if (
        left != right
        or not mutations
        or not all(
            row["sha256"] not in {parent["sha256"] for parent in right[0]["ranked"]}
            for row in mutations
        )
    ):
        raise RuntimeError(
            "official Chrome smoke: parallel/resumed generations or weight change differ"
        )
    initial = torch.load(resumed / "weights/initial.pt", weights_only=True)
    last = resumed / "weights" / f"{right[-1]['generation']:05d}.pt"
    evidence = root / "smoke-evidence"
    if not (evidence / "verified.json").exists():
        record_network(evidence, last, phase1_seeds()["development"][0])
    save_json(
        report,
        {
            "result": read(resumed / "complete.json"),
            "parallel_complete_generation_hash": digest_state(right),
            "initial_champion_genome": initial["individual"]["sha256"],
            "final_champion_genome": right[-1]["ranked"][0]["sha256"],
            "mutations_with_new_genomes": len(mutations),
            "verified_replay": read(evidence / "verified.json"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-0"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase4_0.toml"))
    parser.add_argument("--vault", type=Path)
    parser.add_argument("command", choices=("prepare", "benchmark", "smoke", "train", "all"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.root
    config = GeneticConfig.load(args.config)
    if config != GeneticConfig():
        raise ValueError("Phase 4.0 requires the original fixed main configuration")
    with session(root):
        if args.command in ("prepare", "all") and not (root / "training-seeds.json").is_file():
            prepare(root, config, args.vault)
        if args.command == "prepare":
            return
        plan = read(root / "training-seeds.json")["runs"]
        panel = np.asarray(read(root / "diagnostic-panel.json"), dtype=np.float32)
        performance = benchmark(root, plan, panel)
        if args.command == "benchmark":
            return
        workers = performance["selected_workers"]
        smoke(root, plan, panel, workers)
        if args.command == "smoke":
            return
        results = {}
        for name in RUNS:
            print(json.dumps({"event": "start_or_resume", "run": name}), flush=True)
            with resource_samples() as samples:
                results[name] = train(root / name, name, config, plan[name], workers, panel)
            report = root / name / "resources.json"
            if not report.is_file():
                save_json(report, {"samples": len(samples), "resources": resources(samples)})
            print(json.dumps({"event": "complete", "run": name, **results[name]}), flush=True)
        save_json(
            root / "trained.json",
            {"runs": results, "total_transitions": sum(r["step"] for r in results.values())},
        )


if __name__ == "__main__":
    main()
