import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from chrome_dino.dqn import QNetwork
from chrome_dino.dqn_evaluation import load_weights, record_network, verify_network
from chrome_dino.evaluation_seeds import check_distinct, phase1_seeds
from chrome_dino.genetic import (
    GENES,
    GeneticConfig,
    GeneticPolicy,
    breed,
    diversity,
    gene_hash,
    genes_from_weights,
    initial_population,
    randomized,
    rank_population,
    torch_weights,
)
from chrome_dino.genetic_training import open_batch, publish_model, read, train, training_manifest

SMALL = GeneticConfig(
    population=4,
    elite=1,
    parents=2,
    offspring=2,
    immigrants=1,
    max_steps=10,
    budget=29,
    interval=7,
)
PANEL = np.zeros((2, 27), dtype=np.float32)
SEEDS = {
    "initial": 1,
    "parents": 2,
    "mutation": 3,
    "immigrants": 4,
    "courses": [[17, 18], [19, 20], [21, 22]],
}


def streams():
    return {
        key: np.random.default_rng(SEEDS[key])
        for key in ("initial", "parents", "mutation", "immigrants")
    }


def test_gene_conversion_and_cpu_inference():
    genes = randomized(42)
    model = QNetwork().eval()
    weights = torch_weights(genes)
    model.load_state_dict(weights)
    assert sum(p.numel() for p in model.parameters()) == GENES == 6147
    np.testing.assert_array_equal(genes_from_weights(weights), genes)
    inputs = np.random.default_rng(46).normal(size=(8, 27)).astype(np.float32)
    with torch.inference_mode():
        reference = model.activations(torch.from_numpy(inputs))
    for individual, expected in zip(
        GeneticPolicy(genes).activations(torch.from_numpy(inputs)), reference, strict=True
    ):
        torch.testing.assert_close(individual, expected)
    with pytest.raises(ValueError, match="finite"):
        GeneticPolicy(np.full(GENES, np.nan, np.float32))


def test_initialization_separate_genomes_and_reproducibility():
    genes, individual = initial_population(SMALL, streams()["initial"])
    other, repeated = initial_population(SMALL, streams()["initial"])
    np.testing.assert_array_equal(genes, other)
    assert individual == repeated
    assert len({row["sha256"] for row in individual}) == SMALL.population


def test_selection_and_all_genetic_operators():
    rng = streams()
    genes, whole = initial_population(SMALL, rng["initial"])
    trial = [
        {"individual_index": i, "course": course, "distance": distance + course, "steps": ticks}
        for i, (distance, ticks) in enumerate(((10, 12), (10, 18), (10, 18), (11, 11)))
        for course in range(2)
    ]
    ranking = rank_population(whole, trial[::-1], SMALL.courses)
    assert [row["id"] for row in ranking] == [3, 1, 2, 0]
    assert ranking[0]["fitness"] == 11.5
    with pytest.raises(ValueError, match="complete"):
        rank_population(whole, trial[:-1], SMALL.courses)
    born, lineage = breed(SMALL, 1, genes, ranking, rng)
    repeated, metadata = breed(SMALL, 1, genes, ranking, streams())
    np.testing.assert_array_equal(born, repeated)
    assert lineage == metadata
    np.testing.assert_array_equal(born[0], genes[3])
    assert lineage[0] == whole[3]
    for i in (1, 2):
        row = lineage[i]
        assert row["id"] == i + SMALL.population
        assert row["parent_id"] in (3, 1)
        parent = genes[row["parent_id"]]
        noise = np.random.default_rng(row["seed"]).normal(0, SMALL.sigma, GENES).astype(np.float32)
        np.testing.assert_array_equal(born[i], parent + noise)
    np.testing.assert_array_equal(born[3], randomized(lineage[3]["seed"]))
    assert lineage[3]["parent_id"] is None
    assert [row["sha256"] for row in lineage] == [gene_hash(genome) for genome in born]


def test_identical_genomes_have_no_diversity():
    identical = np.tile(randomized(13), (4, 1))
    result = diversity(identical, PANEL)
    assert result["gene_variance"] == result["mean_pairwise_l2"] == 0
    assert result["action_disagreement"] == 0


def test_weight_metadata_and_loading(tmp_path):
    genes, whole = initial_population(SMALL, streams()["initial"])
    manifest = training_manifest("GA-test", SMALL, 1, SEEDS, PANEL)
    file = tmp_path / "model.pt"
    publish_model(file, manifest, 0, -1, whole[0], genes[0])
    model, checkpoint = load_weights(file)
    assert checkpoint["individual"] == whole[0]
    np.testing.assert_array_equal(
        model.forward(PANEL[0])[-1], GeneticPolicy(genes[0]).forward(PANEL[0])[-1]
    )
    with pytest.raises(ValueError, match="metadata"):
        publish_model(file, manifest, 1, -1, whole[0], genes[0])


class FakeChrome:
    def __init__(self, max_steps):
        self.max_steps = max_steps

    def reset(self, *, seed):
        self.state = {
            "seed": seed,
            "x": 0,
            "distance": 0.0,
            "tick": 0,
            "score": 0,
            "jumping": False,
            "ducking": False,
            "diving": False,
            "speed": 6,
            "height": 0,
            "obstacles": [],
        }
        return PANEL[0], {}

    def step(self, action):
        tick = self.state["tick"] + 1
        distance = self.state["distance"] + 6 + action
        self.state = {
            **self.state,
            "tick": tick,
            "distance": distance,
            "score": int(distance // 10),
        }
        end = tick == min(self.max_steps, 2 + self.state["seed"] % 2)
        return PANEL[0], 0.01, False, end, {"end_reason": "step_limit" if end else None}


@contextmanager
def fake_batch(workers, max_steps):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    with ThreadPoolExecutor(workers) as pool:
        yield SimpleNamespace(envs=[FakeChrome(max_steps) for _ in range(workers)], pool=pool)


def test_exact_budget_parallel_order_and_resume(tmp_path):
    left, right = (tmp_path / name for name in ("sequential", "resumed"))
    expected = train(left, "test", SMALL, SEEDS, 1, PANEL, batch_factory=fake_batch)
    paused = train(right, "test", SMALL, SEEDS, 2, PANEL, pause_after=3, batch_factory=fake_batch)
    assert paused["active_episodes"]
    actual = train(right, "test", SMALL, SEEDS, 2, PANEL, batch_factory=fake_batch)
    assert expected["step"] == actual["step"] == 29
    assert expected["complete_generations"] == actual["complete_generations"] == 1
    assert actual["restore_steps"] > 0
    assert sorted(p.name for p in (right / "weights").glob("*.pt")) == ["00000.pt", "initial.pt"]
    assert read(left / "generations/00000.json") == read(right / "generations/00000.json")
    row = read(right / "generations/00000.json")
    assert [r["seed"] for r in row["episodes"]] == [17, 18] * SMALL.population
    assert {r["reason"] for r in row["episodes"]} == {"step_limit"}
    assert sum(r["steps"] for r in row["episodes"]) == row["step"] == 20
    checkpoint = right / read(right / "latest.json")["path"]
    with checkpoint.open("ab") as stream:
        stream.write(b"checksum tampering")
    # A completed experiment is never rerun.
    assert train(right, "test", SMALL, SEEDS, 2, PANEL, batch_factory=fake_batch) == actual
    (right / "complete.json").unlink()
    recovered = train(right, "test", SMALL, SEEDS, 2, PANEL, batch_factory=fake_batch)
    assert recovered["step"] == actual["step"]
    assert recovered["complete_generations"] == actual["complete_generations"]
    assert recovered["done_episodes"] == actual["done_episodes"]
    assert checkpoint.read_bytes().endswith(b"checksum tampering")
    assert right / read(right / "latest.json")["path"] != checkpoint


def test_default_phase_config():
    assert GeneticConfig.load(Path("configs/phase4_0.toml")) == GeneticConfig()
    with pytest.raises(ValueError, match="population"):
        replace(GeneticConfig(), population=31)


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")


def test_course_isolation(scripts):
    from phase4_0_train import allocate

    protected = [seed for split in phase1_seeds().values() for seed in split]
    config = replace(SMALL, budget=300)
    allocated = allocate(config, set(protected))
    assert len(allocated["GA-A"]["courses"]) == 38
    all_courses = [
        seed for row in allocated.values() for course in row["courses"] for seed in course
    ]
    check_distinct([*protected, *all_courses])
    assert allocated == allocate(config, set(protected))
    streams_all = [
        row[key]
        for row in allocated.values()
        for key in ("initial", "parents", "mutation", "immigrants")
    ]
    assert len(set(streams_all)) == len(streams_all)


def test_assessment_uses_last_complete_generation(scripts):
    from phase4_0_eval import assessment_plan

    mapping, steps = assessment_plan(
        {
            19_987: {"generation": 0},
            900_000: {"generation": 4},
            999_901: {"generation": 5},
            1_025_000: {"generation": 6},
            1_999_951: {"generation": 7},
        }
    )
    assert mapping[10_000] == 0
    assert mapping[25_000] == 19_987
    assert mapping[1_000_000] == 999_901
    assert mapping[2_000_000] == 1_999_951
    assert len(steps) == len(set(steps))


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires pinned Chrome")
def test_native_ga_trace_and_exception_cleanup(tmp_path):
    genes, population = initial_population(SMALL, streams()["initial"])
    checkpoint = tmp_path / "model.pt"
    publish_model(
        checkpoint,
        training_manifest("GA-test", SMALL, 1, SEEDS, PANEL),
        0,
        -1,
        population[0],
        genes[0],
    )
    evidence = tmp_path / "evidence"
    checked = record_network(evidence, checkpoint, phase1_seeds()["development"][0])
    with (evidence / "nn.jsonl").open(encoding="utf-8") as stream:
        header, first = json.loads(next(stream)), json.loads(next(stream))
    assert header["policy"] == "fixed_ga"
    assert header["genome_sha256"] == population[0]["sha256"]
    assert len(first["action_scores"]) == 3
    assert len(first["hidden1"]) == len(first["hidden2"]) == 64
    assert checked["tick"] > 0
    verify_network(evidence, checkpoint)
    with pytest.raises(RuntimeError, match="simulated fault"), open_batch(1, 10) as batch:
        env = batch.envs[0]
        env.reset(seed=17)
        process = env.backend._process
        profile = Path(env.backend._profile.name)
        raise RuntimeError("simulated fault")
    assert process.poll() is not None
    assert not profile.exists()
