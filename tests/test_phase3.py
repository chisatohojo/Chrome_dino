import json
import os
from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chrome_dino import CHROMIUM_ENV_VERSION
from chrome_dino.chromium_observation import OBSERVATION_VERSION
from chrome_dino.ddqn_diagnostics import (
    EncounterTracker,
    discounted_returns,
    encounter_summary,
    replay_distribution,
    return_summary,
    stability,
    target_gap,
)
from chrome_dino.ddqn_pairing import PAIRS, allocate, tensor_digest
from chrome_dino.dqn import DQN, Batch, DQNConfig, QNetwork, Replay, double_dqn_target, dqn_target
from chrome_dino.dqn_evaluation import load_weights, record_network
from chrome_dino.dqn_training import digest_state, save_immutable, train
from chrome_dino.evaluation import EXPECTED_BUILD, save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault


def model_with_q(values):
    model = QNetwork()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor(values))
    return model


def test_double_target_uses_online_argmax_target_gather_and_masks_only_collision():
    online = model_with_q([1.0, 5.0, 4.0])
    target = model_with_q([8.0, 2.0, 3.0])
    obs = torch.zeros((3, 27))
    batch = Batch(
        obs,
        torch.zeros(3, dtype=torch.long),
        torch.ones(3),
        obs,
        torch.tensor([True, False, False]),
        torch.tensor([False, True, False]),
    )
    expected = double_dqn_target(online, target, batch, 0.5)
    torch.testing.assert_close(expected, torch.tensor([1.0, 2.0, 2.0]))
    torch.testing.assert_close(dqn_target(target, batch, 0.5), torch.tensor([1.0, 5.0, 5.0]))
    assert expected.grad_fn is None
    assert all(p.grad is None for p in online.parameters())
    assert all(p.grad is None for p in target.parameters())


def test_shared_target_gap_is_not_realized_return_bias():
    a, b = model_with_q([1.0, 5.0, 4.0]), model_with_q([8.0, 2.0, 3.0])
    report = target_gap(a, b, torch.zeros((3, 27)), 0.5)
    assert report["argmax_agreement"] == 0
    assert report["bootstrap_gap_mean"] == 6
    assert report["bellman_target_gap_mean"] == 3


def test_algorithm_identification_and_legacy_lightweight_weights(tmp_path):
    config = DQNConfig()
    assert config.algorithm == "dqn"
    with pytest.raises(ValueError, match="algorithm"):
        DQNConfig(algorithm="unknown")
    manifest = {
        "browser": EXPECTED_BUILD,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation": OBSERVATION_VERSION,
        "dqn": {},
    }
    model = model_with_q([1.0, 2.0, 3.0])
    path = save_immutable(
        tmp_path / "legacy.pt", {"manifest": manifest, "online": model.state_dict()}
    )
    loaded_model, loaded = load_weights(path)
    assert loaded["manifest"]["dqn"]["algorithm"] == "dqn"
    assert tensor_digest(model.state_dict()) == tensor_digest(loaded_model.state_dict())
    manifest["dqn"] = {"algorithm": "double_dqn"}
    modern = save_immutable(
        tmp_path / "modern.pt", {"manifest": manifest, "online": model.state_dict()}
    )
    assert load_weights(modern)[1]["manifest"]["dqn"]["algorithm"] == "double_dqn"


def test_paired_allocation_reuses_exact_training_streams_and_keeps_vault_private(tmp_path):
    base, root, vault = tmp_path / "base", tmp_path / "new", tmp_path / "vault"
    metadata = prepare_vault(vault)
    final = json.loads(vault.read_text())
    prior = {}
    for i, (name, _) in enumerate(PAIRS):
        spec = {
            "environment": [derive(f"test/paired/{name}", 0)],
            "initialization": i + 1,
            "exploration": i + 4,
            "sampling": i + 7,
        }
        prior[name] = spec
        learner = DQN(DQNConfig(), spec["initialization"])
        cfg = asdict(learner.config)
        cfg.pop("algorithm")
        manifest = {
            "browser": EXPECTED_BUILD,
            "environment_version": CHROMIUM_ENV_VERSION,
            "observation": OBSERVATION_VERSION,
            "experiment": name,
            "seeds_sha256": digest_state(spec),
            "dqn": cfg,
        }
        save_immutable(
            base / name / "weights/0000000.pt",
            {"manifest": manifest, "online": learner.online.state_dict()},
        )
    save_json(
        base / "training-seeds.json",
        {"runs": prior, "final_commitment": metadata["final_commitment"]},
    )
    allocate(base, root, vault, DQNConfig(algorithm="double_dqn"))
    recorded = (root / "training-seeds.json").read_text()
    allocation = json.loads(recorded)["runs"]
    assert final["salt"] not in recorded
    for before, after in PAIRS:
        assert prior[before] == allocation[after]
    check_distinct(
        [
            *allocation["smoke"]["environment"],
            *final["final"],
            *phase1_seeds()["development"],
            *phase1_seeds()["validation"],
            *(r["environment"][0] for r in prior.values()),
        ]
    )


def test_discounted_returns_only_use_complete_collision_episodes():
    np.testing.assert_allclose(
        discounted_returns([1.0, 2.0, -4.0], 0.5, "collision"), [1.0, 0.0, -4.0]
    )
    assert discounted_returns([1.0, 2.0, -4.0], 0.5, "step_limit") is None
    summary = return_summary(np.array([[2, 1, 0, 6, 3], [1, 2, 2, 9, 2]]))
    assert summary["overall"] == {
        "frames": 2,
        "signed_mean": 0,
        "mae": 1,
        "rmse": 1,
        "quantiles": pytest.approx([-0.9, -0.5, 0, 0.5, 0.9]),
    }
    assert summary["obstacle"]["pterodactyl"]["signed_mean"] == -1


def test_drawdown_uses_only_previous_peak_and_auc_uses_actual_transition_spacing():
    points = [
        {"step": x, "summary": {"median": y}} for x, y in [(0, 10), (10, 20), (30, 8), (100, 30)]
    ]
    result = stability(points, 50, 25)
    assert result["retention"] == 0.5
    assert result["drawdown"] == 0.6
    assert (result["drawdown_from"], result["drawdown_to"]) == (10, 30)
    assert result["auc_score_transitions"] == 1760


def test_replay_distribution_observations_and_age_after_wrap():
    replay = Replay(3, 7)
    obs = np.zeros(27, dtype=np.float32)
    for i in range(4):
        obs[0] = (6 + i) / 14
        obs[9] = i % 2
        obs[17] = i % 2
        replay.append(obs, i % 3, 0.03, obs, i == 3, False)
    report = replay_distribution(replay.snapshot())
    assert report["kind"] == {"cactusSmall": 0, "cactusLarge": 0, "pterodactyl": 2, "none": 1}
    assert report["collision_fraction"] == pytest.approx(1 / 3)
    assert report["bird_speed_fraction"] == pytest.approx(1 / 3)
    assert sum(report["age_transitions"]["counts"]) == 3


def test_bird_tracker_keeps_separate_pass_and_estimated_collision():
    tracker = EncounterTracker()
    state = {"x": 50, "width": 44, "diving": False, "crashed": False, "obstacles": []}
    bird = {"kind": "pterodactyl", "altitude": 50, "x": 140, "width": 40}
    state["obstacles"] = [bird]
    tracker.advance(state)
    tracker.observe(state, 1, [0, 1, 0])
    state["obstacles"] = [{**bird, "x": 8}, {**bird, "x": 150}]
    tracker.advance(state)
    tracker.observe(state, 2, [0, 1, 2])
    state["obstacles"] = [{**bird, "x": 80}]
    state["crashed"] = True
    tracker.advance(state)
    summary = encounter_summary(tracker.encounters)["bird_altitudes_px"]["50"]
    assert summary["encounters"] == 2
    assert (summary["passed"], summary["estimated_collisions"]) == (1, 1)


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_native_ddqn_resume_and_trace(tmp_path):
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed = {
            "initialization": 51,
            "exploration": 52,
            "sampling": 53,
            "environment": [41, 42, 43, 44],
        }
        config = DQNConfig(algorithm="double_dqn", warmup=8, batch=8, capacity=64, target_every=2)
        path = tmp_path / "staged"
        train(path, "test", seed, config, 20)
        train(path, "test", seed, config, 48, resume=path / "full/0000020.pt")
        control = tmp_path / "continuous"
        train(control, "test", seed, config, 48)
        resumed = torch.load(path / "full/0000048.pt", weights_only=True)
        reference = torch.load(control / "full/0000048.pt", weights_only=True)
        assert resumed["states"] == reference["states"]
        assert resumed["updates"] == reference["updates"] == 10
        assert tensor_digest(resumed["online"]) == tensor_digest(reference["online"])
        evidence = record_network(tmp_path / "evidence", path / "weights/0000048.pt", 7)
        assert evidence["tick"] > 0
    finally:
        torch.set_num_threads(prior)


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_legacy_full_checkpoint_resumes_only_as_regular_dqn(tmp_path):
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed = {
            "initialization": 61,
            "exploration": 62,
            "sampling": 63,
            "environment": [51, 52, 53, 54],
        }
        config = DQNConfig(warmup=8, batch=8, capacity=64)
        train(tmp_path, "legacy", seed, config, 20)
        source = tmp_path / "full/0000020.pt"
        old = torch.load(source, weights_only=True)
        old["manifest"]["dqn"].pop("algorithm")
        legacy = save_immutable(tmp_path / "legacy.pt", old)
        save_json(tmp_path / "manifest.json", old["manifest"])
        with pytest.raises(ValueError, match="same configuration"):
            train(
                tmp_path,
                "legacy",
                seed,
                DQNConfig(**old["manifest"]["dqn"], algorithm="double_dqn"),
                28,
                resume=legacy,
            )
        resumed = train(tmp_path, "legacy", seed, config, 28, resume=legacy)
        assert resumed["updates"] == 5
    finally:
        torch.set_num_threads(prior)
