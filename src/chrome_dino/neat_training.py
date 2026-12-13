"""Train NEAT under a hard transition budget on isolated official Chrome instances."""

import random
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import neat
import numpy as np

from . import CHROMIUM_ENV_VERSION
from .chromium_observation import OBSERVATION_VERSION
from .dqn_training import digest_file, digest_state
from .evaluation import EXPECTED_BUILD, save_json
from .genetic import rank_population
from .genetic_training import drive_generations, open_batch, read, restore_checkpoint
from .neuroevolution import (
    INPUTS,
    LIBRARY_VERSION,
    OUTPUTS,
    NeatPolicy,
    advance_population,
    config_from,
    genome_data,
    genome_from_data,
    isolated_random,
    population_diagnostics,
    restore_population,
    save_population,
)

RUNS = tuple(f"NEAT-{label}" for label in "ABC")


@dataclass(frozen=True)
class Experiment:
    population: int = 32
    courses: int = 2
    max_steps: int = 9000
    budget: int = 2_000_000
    interval: int = 25_000

    @classmethod
    def load(cls, path):
        with path.open("rb") as source:
            return cls(**tomllib.load(source)["experiment"])


def individual(population, uid, policy):
    genome = population.population[uid]
    return {
        "id": uid,
        "species": population.species.get_species_id(uid),
        "parents": list(population.reproduction.ancestors[uid]),
        "sha256": digest_state(genome_data(genome)),
        "structure": policy.structure(genome),
        "mutation": getattr(genome, "structural_changes", {}),
        "different_parent_topologies": getattr(genome, "different_parent_topologies", False),
    }


def publish_model(path, manifest, step, gen, details, genome):
    graph = genome_data(genome)
    if digest_state(graph) != details["sha256"]:
        raise ValueError("NEAT genome does not match the recorded metadata")
    model = {
        "manifest": manifest,
        "step": step,
        "generation": gen,
        "individual": details,
        "graph": graph,
    }
    if path.exists():
        if read(path) != model:
            raise ValueError(f"recorded model differs: {path.name}")
    else:
        save_json(path, model)


def load_model(path):
    record = read(path)
    manifest = record["manifest"]
    if (
        manifest["policy"],
        manifest["neat_python"],
        manifest["browser"],
        manifest["environment_version"],
        manifest["observation"],
    ) != ("neat", LIBRARY_VERSION, EXPECTED_BUILD, CHROMIUM_ENV_VERSION, OBSERVATION_VERSION):
        raise ValueError("NEAT model environment or version differs")
    from importlib.metadata import version

    if version("neat-python") != LIBRARY_VERSION:
        raise ValueError("NEAT runtime version differs")
    graph = record["graph"]
    if graph["inputs"] != list(INPUTS) or graph["outputs"] != list(OUTPUTS):
        raise ValueError("unexpected NEAT observation or action mapping")
    if digest_state(graph) != record["individual"]["sha256"]:
        raise ValueError("NEAT model checksum differs")
    config = SimpleNamespace(
        genome_config=SimpleNamespace(
            input_keys=list(INPUTS),
            output_keys=list(OUTPUTS),
            aggregation_function_defs=neat.aggregations.AggregationFunctionSet(),
            activation_defs=neat.activations.ActivationFunctionSet(),
        )
    )
    return NeatPolicy(genome_from_data(record["individual"]["id"], graph), config), record


def train(
    root,
    name,
    spec,
    neat_path,
    seeds,
    workers,
    panel,
    *,
    pause_after=None,
    batch_factory=open_batch,
):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "experiment": name,
        "policy": "neat",
        "neat_python": LIBRARY_VERSION,
        "browser": EXPECTED_BUILD,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation": OBSERVATION_VERSION,
        "experiment_config": asdict(spec),
        "neat_config_sha256": digest_file(neat_path),
        "workers": workers,
        "seeds_sha256": digest_state(seeds),
        "panel_sha256": digest_state(panel.tolist()),
    }
    metadata, cursor, complete = (
        root / filename for filename in ("manifest.json", "latest.json", "complete.json")
    )
    if metadata.exists():
        if read(metadata) != manifest:
            raise ValueError("resume requires the original NEAT settings")
    else:
        save_json(metadata, manifest)
    if complete.exists():
        return read(complete)
    config = config_from(neat_path, spec.population)
    fresh = not cursor.exists() and not (root / "receipts").is_dir()
    if fresh:
        with isolated_random(random.Random(seeds["neat"]).getstate()):
            population = neat.Population(config)
            rng = random.getstate()
        state = {
            "manifest": manifest,
            "generation": 0,
            "step": 0,
            "next_job": 0,
            "episodes": [],
            "active": [],
            "courses": seeds["courses"][0],
            "done_episodes": 0,
            "done_individuals": 0,
            "complete_generations": 0,
            "seconds": 0.0,
            "restore_steps": 0,
            "transition": {},
            "performance": {},
        }
        uid = min(population.population)
        genome = population.population[uid]
        publish_model(
            root / "weights/initial.json",
            manifest,
            0,
            -1,
            individual(population, uid, NeatPolicy(genome, config)),
            genome,
        )
    else:
        state = restore_checkpoint(root, cursor, manifest)
        population = restore_population(config, state["neat_population"])
        rng = state["neat_population"]["rng"]
    policies = {}

    def make_policies():
        started = perf_counter()
        policies.clear()
        policies.update(
            (uid, NeatPolicy(genome, config))
            for uid, genome in sorted(population.population.items())
        )
        state["performance"].setdefault("build_seconds", perf_counter() - started)
        return [SimpleNamespace(act=policy.measured_action) for policy in policies.values()]

    def snapshot():
        state["neat_population"] = save_population(population, rng)

    def evaluate():
        identities = [individual(population, uid, policy) for uid, policy in policies.items()]
        ranked = rank_population(identities, state["episodes"], spec.courses)
        for row in ranked:
            population.population[row["id"]].fitness = row["fitness"]
        return ranked, ranked[0]["fitness"]

    def publish(ranked):
        generation = state["generation"]
        species = population.species.species
        fitness = [row["fitness"] for row in ranked]
        summary = {
            "generation": generation,
            "step": state["step"],
            "courses": state["courses"],
            "ranked": ranked,
            "episodes": sorted(
                state["episodes"], key=lambda row: (row["individual_index"], row["course"])
            ),
            "fitness": dict(
                zip(
                    ("minimum", "q1", "median", "q3", "maximum"),
                    np.quantile(fitness, (0, 0.25, 0.5, 0.75, 1)).tolist(),
                    strict=True,
                )
            )
            | {"mean": mean(fitness)},
            "species": [
                {
                    "id": sid,
                    "size": len(item.members),
                    "created": item.created,
                    "age": generation - item.created + 1,
                    "last_improved": item.last_improved,
                    "fitness": mean(item.get_fitnesses()),
                    "best_fitness": max(item.get_fitnesses()),
                    "prior_adjusted_fitness": item.adjusted_fitness,
                }
                for sid, item in species.items()
            ],
            "transition": state["transition"],
            "diversity": population_diagnostics(population.population, policies, panel),
            "innovation_counter": population.reproduction.innovation_tracker.global_counter,
        }
        path = root / "generations" / f"{generation:05d}.json"
        if path.exists():
            if read(path) != summary:
                raise ValueError("completed NEAT generation differs")
        else:
            save_json(path, summary)
        best = ranked[0]
        publish_model(
            root / "weights" / f"{generation:05d}.json",
            manifest,
            state["step"],
            generation,
            best,
            population.population[best["id"]],
        )
        timing = root / "timing" / f"{generation:05d}.json"
        if not timing.exists():
            samples = sum(policy.samples for policy in policies.values())
            elapsed = sum(policy.sample_seconds for policy in policies.values())
            save_json(
                timing,
                {
                    **state["performance"],
                    "inference_samples": samples,
                    "inference_mean_us": elapsed * 1e6 / samples if samples else None,
                },
            )

    def advance(_ranked):
        nonlocal rng
        started = perf_counter()
        previous = set(population.population)
        with isolated_random(rng):
            events = advance_population(population)
            rng = random.getstate()
        offspring = [genome for uid, genome in population.population.items() if uid not in previous]
        changes = Counter()
        for genome in offspring:
            changes.update({key: len(value) for key, value in genome.structural_changes.items()})
        state["transition"] = {
            **events,
            "crossovers": len(offspring),
            "distinct_parent_crossovers": sum(
                len(set(population.reproduction.ancestors[g.key])) == 2 for g in offspring
            ),
            "different_parent_topologies": sum(g.different_parent_topologies for g in offspring),
            "structural_changes": dict(changes),
        }
        state["performance"] = {"reproduction_and_speciation_seconds": perf_counter() - started}

    return drive_generations(
        root,
        name,
        spec,
        seeds,
        workers,
        state,
        fresh,
        make_policies=make_policies,
        evaluate_generation=evaluate,
        publish=publish,
        advance=advance,
        snapshot=snapshot,
        pause_after=pause_after,
        batch_factory=batch_factory,
    )
