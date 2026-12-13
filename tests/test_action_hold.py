import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chrome_dino.action_hold import ActionHold, start_probability
from chrome_dino.dqn import DQN, DQNConfig, choose
from chrome_dino.dqn_evaluation import record_network, verify_network
from chrome_dino.dqn_training import normalized_manifest, train
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault
from chrome_dino.exploration_metrics import decision_summary
from chrome_dino.exploration_seeds import GROUPS, LETTERS, ORDER, allocate


def hold(slots=3, low=1, high=12):
    return ActionHold(slots, low, high, np.random.default_rng(27), np.random.default_rng(28))


def greedy(indices):
    return [2] * len(indices)


def test_mode_and_legacy_defaults():
    assert DQNConfig().exploration_mode == "per_tick"
    for algorithm in ("dqn", "double_dqn"):
        old = {"dqn": {"algorithm": algorithm}}
        config = DQNConfig(**normalized_manifest(old)["dqn"])
        assert config.algorithm == algorithm and config.exploration_mode == "per_tick"
    with pytest.raises(ValueError, match="exploration"):
        DQNConfig(exploration_mode="invalid")


@pytest.mark.parametrize("epsilon", [0, 0.05, 0.3, 0.7, 1])
def test_tick_fraction_and_uniform_hold(epsilon):
    explorer = hold(128)
    counts = np.zeros(13, dtype=int)
    n = 0
    for _ in range(3000):
        for d in explorer.decide(128, epsilon, greedy):
            n += d.source != "greedy"
            counts[d.drawn] += 1
    assert abs(n / 384000 - epsilon) < 0.02
    if epsilon:
        assert counts[1:].min() > 0
        assert np.allclose(counts[1:] / counts[1:].sum(), 1 / 12, atol=0.02)
    if epsilon == 1:
        assert n == 384000
    if epsilon == 0:
        assert n == 0


def test_start_probability_uses_tick_units():
    p = start_probability(0.5, 1, 12)
    assert p == pytest.approx(2 / 15)
    assert p * 6.5 / (1 - p + p * 6.5) == pytest.approx(0.5)


def test_reset_only_ends_one_slot_and_restore_matches_rng():
    source = hold(2, 5, 5)
    first = source.decide(2, 1, greedy)
    assert [d.remaining for d in first] == [4, 4]
    source.reset(0)
    assert source.remaining == [0, 4]
    saved = source.snapshot()
    clone = hold(2, 5, 5)
    clone.restore(saved)
    clone.rng.bit_generator.state = source.rng.bit_generator.state
    next_pair = source.decide(2, 1, greedy)
    assert next_pair == clone.decide(2, 1, greedy)
    assert next_pair[0].source == "start" and next_pair[1].source == "hold"
    assert next_pair[1].action == first[1].action
    for _ in range(19):
        pair = source.decide(2, 1, greedy)
        assert pair == clone.decide(2, 1, greedy)


@pytest.mark.skipif(os.environ.get("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_native_resume_during_hold(tmp_path):
    seed = {
        "environment": list(range(100, 110)),
        "initialization": 3,
        "exploration": 4,
        "sampling": 5,
        "hold": 6,
    }
    config = DQNConfig(
        algorithm="double_dqn",
        exploration_mode="action_hold",
        hold_min=12,
        hold_max=12,
        warmup=8,
        capacity=32,
        batch=4,
    )
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        resumed, original = tmp_path / "resumed", tmp_path / "original"
        train(resumed, "test", seed, config, 14, telemetry=True)
        middle = resumed / "full/0000014.pt"
        assert torch.load(middle, weights_only=True)["action_hold"]["remaining"] == [5, 5]
        train(resumed, "test", seed, config, 48, resume=middle, telemetry=True)
        train(original, "test", seed, config, 48, telemetry=True)
        left = torch.load(resumed / "full/0000048.pt", weights_only=True)
        right = torch.load(original / "full/0000048.pt", weights_only=True)
        assert left["episodes"] == right["episodes"] and left["states"] == right["states"]
        assert left["action_hold"] == right["action_hold"]
        assert all(torch.equal(v, right["online"][k]) for k, v in left["online"].items())
        assert all(
            torch.equal(v, right["replay"]["arrays"][k])
            for k, v in left["replay"]["arrays"].items()
        )
        intervals = [
            json.loads(line)
            for path in resumed.glob("events-*.jsonl")
            for line in path.read_text().splitlines()
            if '"kind": "exploration"' in line
        ]
        assert sum(row["held"] + row["starts"] + row["greedy"] for row in intervals) == 48
        weights = resumed / "weights/0000048.pt"
        trace_path = tmp_path / "trace"
        replay = record_network(trace_path, weights, 48, epsilon=1.0)
        assert replay["tick"] > 100
        trace = [
            json.loads(line) for line in (trace_path / "nn.jsonl").read_text().splitlines()[1:]
        ]
        assert any(row["source"] == "hold" and 0 < row["hold_remaining"] < 12 for row in trace)
        verify_network(trace_path, weights)
    finally:
        torch.set_num_threads(prior)


@pytest.mark.parametrize("algorithm", ["dqn", "double_dqn"])
def test_per_tick_preserves_vectorized_exploration_and_rng(algorithm):
    model = DQN(DQNConfig(algorithm=algorithm), 6).actor
    observations = np.zeros((9, 27), dtype=np.float32)
    rng, reference = np.random.default_rng(8), np.random.default_rng(8)
    epsilon = 0.5
    actual, flags = choose(model, observations, epsilon, rng)
    expected_flags = reference.random(9) < epsilon
    expected = np.empty(9, dtype=int)
    expected[expected_flags] = reference.integers(3, size=int(expected_flags.sum()))
    with torch.inference_mode():
        expected[~expected_flags] = model(torch.from_numpy(observations[~expected_flags])).argmax(1)
    np.testing.assert_array_equal(flags, expected_flags)
    np.testing.assert_array_equal(actual, expected)
    assert rng.bit_generator.state == reference.bit_generator.state


def test_paired_seed_triplets_reserve_neither_old_nor_evaluation_seeds(tmp_path):
    vault = tmp_path / "vault.json"
    metadata = prepare_vault(vault)
    historical = [tmp_path / "phase2.json", tmp_path / "phase3.json"]
    older = [derive("phase2/test-seeds", 0), derive("phase3/test-seeds", 0)]
    for file, seed in zip(historical, older, strict=True):
        save_json(
            file,
            {
                "final_commitment": metadata["final_commitment"],
                "runs": {"old": {"environment": [seed]}},
            },
        )
    allocate(tmp_path / "new", historical, vault, episodes=16, smoke_count=8)
    text = (tmp_path / "new/training-seeds.json").read_text(encoding="utf-8")
    secret = json.loads(vault.read_text(encoding="utf-8"))
    assert secret["salt"] not in text
    data = json.loads(text)
    assert data["order"] == list(ORDER)
    seeds = [
        *older,
        *secret["final"],
        *phase1_seeds()["development"],
        *phase1_seeds()["validation"],
        *data["runs"]["smoke"]["environment"],
    ]
    for letter in LETTERS:
        packs = [data["runs"][f"{mode}-{letter}"] for mode in GROUPS]
        assert packs[0] == packs[1] == packs[2]
        assert (
            len({packs[0][k] for k in ("initialization", "sampling", "exploration", "hold")}) == 4
        )
        seeds.extend(packs[0]["environment"])
    check_distinct(seeds)


@pytest.mark.skipif(os.environ.get("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_collision_ends_in_progress_hold_without_skipping_transitions(tmp_path):
    seed = {
        "environment": list(range(100, 120)),
        "initialization": 3,
        "exploration": 4,
        "sampling": 5,
        "hold": 6,
    }
    config = DQNConfig(exploration_mode="action_hold", hold_min=300, hold_max=300, capacity=1024)
    train(tmp_path, "test", seed, config, 800, telemetry=True)
    snapshot = torch.load(tmp_path / "full/0000800.pt", weights_only=True)
    rows = [
        json.loads(line) for line in next(tmp_path.glob("events-*.jsonl")).read_text().splitlines()
    ]
    collisions = [row for row in rows if row["kind"] == "episode" and row["reason"] == "collision"]
    assert collisions
    replay = snapshot["replay"]
    assert replay["size"] == 800 and replay["arrays"]["terminated"].sum().item() == len(collisions)
    summary = decision_summary([row for row in rows if row["kind"] == "exploration"])
    assert summary["greedy_ticks"] == 0
    assert any(int(k) < 300 for k in summary["realized"])
