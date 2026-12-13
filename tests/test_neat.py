import json
import os
import random
from dataclasses import replace
from pathlib import Path

import neat
import numpy as np
import pytest
import torch
from neat.graphs import creates_cycle
from test_genetic import fake_batch

from chrome_dino.evaluation_seeds import check_distinct, phase1_seeds
from chrome_dino.genetic_training import open_batch, read
from chrome_dino.neat_replay import record, verify
from chrome_dino.neat_training import Experiment, load_model, train
from chrome_dino.neuroevolution import (
    NeatPolicy,
    advance_population,
    config_from,
    genome_data,
    genome_from_data,
    isolated_random,
    restore_population,
    save_population,
)

CONFIG = Path("configs/neat.cfg")
SPEC = Experiment(population=4, courses=2, max_steps=10, budget=64, interval=7)
PANEL = np.eye(27, dtype=np.float32)[:4]
SEEDS = {"neat": 717, "courses": [[17, 18], [19, 20], [21, 22], [23, 24]]}


def test_neat_initial_topology_and_homologous_innovations():
    config = config_from(CONFIG, 32)
    assert Experiment.load(Path("configs/phase4_1.toml")) == Experiment()
    assert config.no_fitness_termination and config.genome_config.feed_forward
    with isolated_random(random.Random(607).getstate()):
        pop = neat.Population(config)
    a, b = list(pop.population.values())[:2]
    assert len(a.nodes) == 3 and len(a.connections) == 81
    assert set(a.connections) == set(b.connections)
    assert [g.innovation for g in a.connections.values()] == [
        g.innovation for g in b.connections.values()
    ]
    assert len({g.innovation for g in a.connections.values()}) == 81
    assert genome_data(a) != genome_data(b)
    assert all(
        g.activation == "tanh" and g.aggregation == "sum" and g.response == 1
        for g in a.nodes.values()
    )


def test_neat_species_mutation_crossover_and_exact_population_roundtrip():
    with isolated_random(random.Random(501).getstate()):
        pop = neat.Population(config_from(CONFIG, 32))
        seen = set()
        shapes = set()
        crossover = 0
        for generation in range(32):
            for genome in pop.population.values():
                genome.fitness = (genome.key % 23) + generation * 0.03
                edges = list(genome.connections)
                assert not any(
                    creates_cycle(edges[:i] + edges[i + 1 :], key) for i, key in enumerate(edges)
                )
                assert len({gene.innovation for gene in genome.connections.values()}) == len(edges)
                shapes.add(len(genome.nodes))
            before = random.getstate()
            checkpoint = save_population(pop, before)
            resumed = restore_population(config_from(CONFIG, 32), checkpoint)
            events = advance_population(pop)
            after = save_population(pop, random.getstate())
            random.setstate(before)
            assert advance_population(resumed) == events
            assert save_population(resumed, random.getstate()) == after
            assert len(pop.population) == 32
            crossover += sum(
                getattr(g, "different_parent_topologies", False) for g in pop.population.values()
            )
            seen.update(pop.species.species)
        assert len(seen) > 1 and len(shapes) > 1 and crossover > 0


def test_neat_fitness_sharing_and_stagnation():
    with isolated_random(random.Random(512).getstate()):
        config = config_from(CONFIG, 32)
        config.species_set_config.compatibility_threshold = 0.09
        pop = neat.Population(config)
        prior = list(pop.species.species.values())
        assert len(prior) > 2
        for item in prior:
            for genome in item.members.values():
                genome.fitness = float(item.key)
            item.fitness_history = [1000.0]
            item.last_improved = 0
        pop.generation = 30
        result = advance_population(pop)
        remaining = [item for item in prior if item.key not in result["species_stagnant"]]
        assert len(remaining) == 2
        low, high = sorted(item.adjusted_fitness for item in remaining)
        assert low == 0 and high > 0


def test_neat_json_graph_exact_inference():
    with isolated_random(random.Random(92).getstate()):
        config = config_from(CONFIG, 4)
        genome = neat.Population(config).population[1]
        genome.mutate_add_node(config.genome_config)
        rebuilt = genome_from_data(1, json.loads(json.dumps(genome_data(genome))))
    first, second = NeatPolicy(genome, config), NeatPolicy(rebuilt, config)
    for obs in PANEL:
        assert first.act(obs) == second.act(obs)
        assert first.trace(obs) == second.trace(obs)
    assert second.structure(rebuilt)["contributing_hidden"] == 1


def test_neat_exact_budget_checkpoint_and_shared_courses(tmp_path):
    direct, resumed = (tmp_path / name for name in ("direct", "resumed"))
    expected = train(direct, "NEAT-test", SPEC, CONFIG, SEEDS, 2, PANEL, batch_factory=fake_batch)
    paused = train(
        resumed, "NEAT-test", SPEC, CONFIG, SEEDS, 2, PANEL, pause_after=3, batch_factory=fake_batch
    )
    assert paused["active_episodes"] > 0
    actual = train(resumed, "NEAT-test", SPEC, CONFIG, SEEDS, 2, PANEL, batch_factory=fake_batch)
    assert actual["step"] == expected["step"] == 64
    assert actual["complete_generations"] == expected["complete_generations"] == 3
    assert actual["restore_steps"] > 0
    for run in (direct, resumed):
        assert len(list((run / "weights").glob("*.json"))) == 4
    for index in range(3):
        path = Path("generations") / f"{index:05d}.json"
        assert read(direct / path) == read(resumed / path)
        assert [row["seed"] for row in read(direct / path)["episodes"]] == SEEDS["courses"][
            index
        ] * 4
    end = [
        torch.load(run / read(run / "latest.json")["path"], weights_only=True)
        for run in (direct, resumed)
    ]
    assert end[0]["neat_population"] == end[1]["neat_population"]
    assert end[0]["active"] == end[1]["active"]
    policy, record_data = load_model(resumed / "weights/00002.json")
    assert record_data["generation"] == 2 and 0 <= policy.act(PANEL[0]) < 3


def test_matching_courses_and_isolated_auxiliary_seeds(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    from phase4_1_train import allocate

    protected = [seed for split in phase1_seeds().values() for seed in split]
    ga = {f"GA-{label}": {"courses": [[100 + x * 2, 101 + x * 2]]} for x, label in enumerate("ABC")}
    plan = allocate(ga, protected)
    for name in ga:
        assert ga[name]["courses"] == plan[name.replace("GA-", "NEAT-")]["courses"]
    check_distinct(
        [
            *protected,
            *(seed for row in plan.values() for course in row["courses"] for seed in course),
        ]
    )


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires pinned Chrome")
def test_native_neat_nodes_and_chrome_process_release(tmp_path):
    train(tmp_path / "training", "NEAT-test", replace(SPEC, budget=24), CONFIG, SEEDS, 1, PANEL)
    weights = tmp_path / "training/weights/initial.json"
    replay = tmp_path / "replay"
    proof = record(replay, weights, phase1_seeds()["development"][0])
    assert proof["tick"] > 0
    verify(replay, weights)
    with (replay / "trace.jsonl").open(encoding="utf-8") as stream:
        header, frame = json.loads(next(stream)), json.loads(next(stream))
    assert len(header["source_graph"]["connections"]) == 81
    assert len(frame["nodes"]) == 30
    with pytest.raises(RuntimeError, match="simulated fault"), open_batch(1, 10) as batch:
        browser = batch.envs[0].backend
        process, profile = browser._process, Path(browser._profile.name)
        raise RuntimeError("simulated fault")
    assert process.poll() is not None and not profile.exists()
