import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chrome_dino.dqn import DQNConfig, Replay, weighted_huber
from chrome_dino.dqn_evaluation import record_network
from chrome_dino.dqn_training import normalized_manifest, train
from chrome_dino.prioritized_replay import PrioritizedReplay, sampled_details, tree_summary
from chrome_dino.priority_diagnostics import summarize_draws


def populate(alpha=0.6, capacity=9):
    ring = PrioritizedReplay(capacity, 823, alpha, 0.00001)
    for slot in range(4):
        obs = np.full(27, slot / 10, dtype=np.float32)
        ring.append(obs, slot % 3, slot / 100, obs, False, False)
    ring.update_priorities(np.arange(4), [1, 2, 4, 8])
    return ring


def test_phase3_settings_and_beta_boundaries():
    config = DQNConfig.load(Path("configs/phase3_3.toml"))
    baseline = DQNConfig.load(Path("configs/phase3_1.toml"))
    assert {k for k in vars(config) if getattr(config, k) != getattr(baseline, k)} == {
        "replay_mode"
    }
    assert config.beta(0) == 0.4 and config.beta(247_499) == config.beta(900_000) == 1
    assert config.beta(100) < config.beta(200)
    with pytest.raises(ValueError, match="priority"):
        DQNConfig(priority_alpha=float("nan"))


@pytest.mark.parametrize("alpha", [0.0, 0.6, 1.0])
def test_proportional_probabilities_and_importance(alpha):
    ring = populate(alpha)
    theoretical = ring.raw_priorities**alpha
    theoretical /= theoretical.sum()
    slots = []
    for _ in range(3000):
        draw = ring.sample(4, beta=1.0)
        assert np.all(draw.indices < ring.size)
        np.testing.assert_allclose(draw.probabilities, theoretical[draw.indices])
        np.testing.assert_allclose(
            draw.weights, theoretical.min() / theoretical[draw.indices], rtol=1e-6
        )
        slots.extend(draw.indices)
    np.testing.assert_allclose(
        np.bincount(slots, minlength=4) / len(slots), theoretical, atol=0.018
    )
    assert torch.equal(ring.sample(4, beta=0).weights, torch.ones(4))
    assert ring.tree.minimum[1] == pytest.approx(1.00001)
    assert ring.tree.maximum[1] == pytest.approx(8.00001)


def test_overwrite_duplicate_max_and_exact_rng_restore():
    ring = populate(capacity=4)
    obs = np.zeros(27, dtype=np.float32)
    ring.append(obs, 1, 0, obs, False, False)
    assert ring.raw_priorities[0] == pytest.approx(8.00001)
    ring.update_priorities([0, 0, 3], [-3, 0.1, 0])
    assert ring.raw_priorities[0] == pytest.approx(3.00001)
    assert ring.raw_priorities[3] == pytest.approx(0.00001)
    assert tree_summary(ring)["evicted"] == 1
    with pytest.raises(ValueError, match="priority"):
        ring.update_priorities([0], [float("inf")])
    copy = PrioritizedReplay(4, 3, 0.6, 0.00001)
    with pytest.raises(ValueError, match="mode mismatch"):
        Replay(4, 3).restore(ring.snapshot())
    copy.restore(ring.snapshot())
    for _ in range(10):
        a, b = ring.sample(4, beta=0.8), copy.sample(4, beta=0.8)
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.probabilities, b.probabilities)
        assert torch.equal(a.weights, b.weights)


def test_importance_scales_each_huber_term_before_averaging():
    q = torch.tensor([1.0, 4.0], requires_grad=True)
    loss = weighted_huber(q, torch.zeros(2), torch.tensor([1.0, 0.25]))
    assert loss.item() == pytest.approx((0.5 + 3.5 * 0.25) / 2)
    loss.backward()
    torch.testing.assert_close(q.grad, torch.tensor([0.5, 0.125]))


def test_uniform_configuration_and_rng_are_unchanged():
    manifest = normalized_manifest({"dqn": {"algorithm": "double_dqn"}})
    assert manifest["dqn"]["replay_mode"] == "uniform"
    ring = Replay(16, 91)
    for i in range(8):
        obs = np.full(27, i, dtype=np.float32)
        ring.append(obs, i % 3, 0.01, obs, False, False)
    expected = np.random.default_rng(91)
    for _ in range(8):
        np.testing.assert_array_equal(ring.sample(4).obs[:, 0], expected.integers(8, size=4))


def test_draw_diagnostics_report_speed_usage_ess_and_duplicates():
    ring = populate()
    ring.arrays["obs"][3, 0] = 0.85
    draw = ring.sample(4, beta=0.7)
    sample = sampled_details(ring, draw, 0.7)
    report = summarize_draws([{"priority_sample": sample, "td_error": [0.4] * 4}])
    expected = draw.indices == 3
    assert report["fast_draw_fraction"] == expected.mean()
    assert report["fast_weighted_fraction"] == pytest.approx(
        float(draw.weights[expected].sum() / draw.weights.sum())
    )
    assert report["ess"]["mean"] == pytest.approx(
        float(draw.weights.sum() ** 2 / draw.weights.square().sum())
    )
    assert report["repeated_draws"] == 4 - len(np.unique(draw.indices))


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires official Chrome")
def test_native_per_resume_keeps_priorities_weights_and_actions_exact(tmp_path):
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
        replay_mode="prioritized",
        warmup=8,
        capacity=32,
        batch=4,
        priority_beta_updates=10,
    )
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        staged, uninterrupted = tmp_path / "staged", tmp_path / "uninterrupted"
        train(staged, "test", seed, config, 20, telemetry=True, detailed_diagnostics=True)
        checkpoint = staged / "full/0000020.pt"
        with pytest.raises(ValueError, match="same configuration"):
            train(
                staged, "test", seed, replace(config, replay_mode="uniform"), 48, resume=checkpoint
            )
        train(
            staged,
            "test",
            seed,
            config,
            48,
            resume=checkpoint,
            telemetry=True,
            detailed_diagnostics=True,
        )
        train(uninterrupted, "test", seed, config, 48, telemetry=True, detailed_diagnostics=True)
        first, second = [
            torch.load(base / "full/0000048.pt", weights_only=True)
            for base in (staged, uninterrupted)
        ]
        assert first["states"] == second["states"] and first["episodes"] == second["episodes"]
        assert first["priority_beta_next"] == second["priority_beta_next"] == 1
        for key in ("priorities", "masses"):
            assert torch.equal(first["replay"][key], second["replay"][key])
        assert first["replay"]["rng"] == second["replay"]["rng"]
        assert all(
            torch.equal(value, second["online"][key]) for key, value in first["online"].items()
        )
        artifact = record_network(tmp_path / "trace", staged / "weights/0000048.pt", 7)
        assert artifact["tick"] > 0
    finally:
        torch.set_num_threads(prior)
