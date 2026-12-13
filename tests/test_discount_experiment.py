import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chrome_dino import CHROMIUM_ENV_VERSION
from chrome_dino.chromium_observation import OBSERVATION_VERSION
from chrome_dino.ddqn_diagnostics import discounted_returns
from chrome_dino.discount_diagnostics import bellman_panel, grouped_return_errors, scaled_error
from chrome_dino.discount_experiment import PAIRS, allocate, confirm_warmup
from chrome_dino.dqn import DQN, Batch, DQNConfig, QNetwork, Replay, double_dqn_target, dqn_target
from chrome_dino.dqn_evaluation import load_weights, record_network, verify_network
from chrome_dino.dqn_training import digest_state, save_immutable, train
from chrome_dino.evaluation import EXPECTED_BUILD, save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault


def test_phase3_2_changes_only_discount():
    control = DQNConfig.load(Path("configs/phase3_1.toml"))
    experiment = DQNConfig.load(Path("configs/phase3_2.toml"))
    assert experiment.gamma == 0.995
    assert {key: value for key, value in vars(experiment).items() if key != "gamma"} == {
        key: value for key, value in vars(control).items() if key != "gamma"
    }


@pytest.mark.parametrize("gamma", [0.99, 0.995])
def test_discount_targets_keep_collision_and_timeout_distinct(gamma):
    online, target = QNetwork(), QNetwork()
    with torch.no_grad():
        online.output.weight.zero_()
        online.output.bias.copy_(torch.tensor([0.0, 1.0, 2.0]))
        target.output.weight.zero_()
        target.output.bias.copy_(torch.tensor([2.0, 3.0, 1.0]))
    states = torch.zeros((3, 27))
    batch = Batch(
        states,
        torch.zeros(3, dtype=torch.long),
        torch.ones(3),
        states,
        torch.tensor([True, False, False]),
        torch.tensor([False, True, False]),
    )
    torch.testing.assert_close(
        dqn_target(target, batch, gamma), torch.tensor([1.0, 1.0 + 3 * gamma, 1.0 + 3 * gamma])
    )
    result = double_dqn_target(online, target, batch, gamma)
    torch.testing.assert_close(result, torch.tensor([1.0, 1.0 + gamma, 1.0 + gamma]))
    assert not result.requires_grad


def test_return_errors_use_the_models_discount_and_mask_truncation():
    actual = discounted_returns(np.array([1, 2, 3]), 0.995, "collision")
    np.testing.assert_allclose(actual, [1 + 2 * 0.995 + 3 * 0.995**2, 2 + 3 * 0.995, 3])
    assert discounted_returns([1, 2, 3], 0.995, "step_limit") is None
    errors = scaled_error(actual + 1, actual)
    assert errors["mae"] == pytest.approx(1.0)
    assert errors["normalized"]["mae"] == pytest.approx(1 / np.abs(actual).mean())
    assert scaled_error(np.array([1]), np.array([0]))["normalized"]["mae"] is None
    empty = grouped_return_errors(np.zeros((0, 5)))
    assert empty["overall"]["frames"] == 0


def test_bellman_panel_records_scale_and_ignores_collision_for_agreement():
    obs = torch.zeros(4, 27)
    batch = Batch(
        obs,
        torch.zeros(4, dtype=torch.long),
        torch.ones(4),
        obs,
        torch.tensor([True, False, True, False]),
        torch.tensor([False, False, False, True]),
    )
    model = QNetwork()
    report, raw = bellman_panel(model, model, batch, 0.995)
    assert report["argmax_agreement"] == 1.0 and report["nonterminated_actions"] == 2
    assert report["q"]["count"] == 12 and report["bellman"]["count"] == 4
    np.testing.assert_array_equal(raw["bellman"][[0, 2]], [1, 1])


def test_matched_seed_allocator_verifies_initial_weights_and_keeps_vault_private(tmp_path):
    control, root, vault = tmp_path / "control", tmp_path / "new", tmp_path / "vault"
    meta = prepare_vault(vault)
    previous = {}
    config = DQNConfig.load(Path("configs/phase3_2.toml"))
    for i, (old, _) in enumerate(PAIRS):
        spec = {
            "environment": [derive(f"unit/phase3-2/{i}", 0)],
            "initialization": i + 10,
            "sampling": i + 20,
            "exploration": i + 30,
            "hold": i + 40,
        }
        previous[old] = spec
        learner = DQN(replace(config, gamma=0.99), spec["initialization"])
        manifest = {
            "browser": EXPECTED_BUILD,
            "environment_version": CHROMIUM_ENV_VERSION,
            "observation": OBSERVATION_VERSION,
            "dqn": asdict(learner.config),
            "seeds_sha256": digest_state(spec),
        }
        save_immutable(
            control / old / "weights/0000000.pt",
            {"manifest": manifest, "step": 0, "updates": 0, "online": learner.online.state_dict()},
        )
    save_json(
        control / "training-seeds.json",
        {"runs": previous, "final_commitment": meta["final_commitment"]},
    )
    allocate(root, [control], vault, config, smoke_count=12)
    text = (root / "training-seeds.json").read_text(encoding="utf-8")
    private = json.loads(vault.read_text(encoding="utf-8"))
    assert private["salt"] not in text
    new = json.loads(text)["runs"]
    for old, name in PAIRS:
        assert new[name] == previous[old]
        assert (
            load_weights(control / old / "weights/0000000.pt")[1]["manifest"]["dqn"]["gamma"]
            == 0.99
        )
    check_distinct(
        [
            *new["smoke"]["environment"],
            *private["final"],
            *phase1_seeds()["development"],
            *phase1_seeds()["validation"],
            *(r["environment"][0] for r in previous.values()),
        ]
    )


def test_warmup_replay_and_event_mismatch_are_detected():
    buffer = Replay(10, 7)
    obs = np.zeros(27, dtype=np.float32)
    for action in (0, 1, 1):
        buffer.append(obs, action, 0.02, obs, False, False)
    reference = Replay(10, 7)
    reference.restore(buffer.snapshot())
    old = {"replay": reference.snapshot()}
    events = [{"step": 3, "kind": "episode", "seed": 7, "passed": 1}]
    assert confirm_warmup(old, buffer, 3, events, events)["completed_episodes"] == 1
    with pytest.raises(ValueError, match="logs differ"):
        confirm_warmup(old, buffer, 3, events, [{**events[0], "passed": 0}])
    buffer.arrays["actions"][0] = 2
    with pytest.raises(AssertionError):
        confirm_warmup(old, buffer, 3, events, events)


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires official Chrome")
def test_native_discount_resume_rejects_a_different_gamma_and_replays(tmp_path):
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
        gamma=0.995,
        warmup=8,
        capacity=32,
        batch=4,
    )
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train(tmp_path, "test", seed, config, 20, telemetry=True, detailed_diagnostics=True)
        middle = tmp_path / "full/0000020.pt"
        with pytest.raises(ValueError, match="same configuration"):
            train(tmp_path, "test", seed, replace(config, gamma=0.99), 28, resume=middle)
        train(
            tmp_path,
            "test",
            seed,
            config,
            28,
            resume=middle,
            telemetry=True,
            detailed_diagnostics=True,
        )
        weights = tmp_path / "weights/0000028.pt"
        path = tmp_path / "trace"
        evidence = record_network(path, weights, 7)
        assert evidence["tick"] > 0
        verify_network(path, weights)
        assert load_weights(weights)[1]["manifest"]["dqn"]["gamma"] == 0.995
    finally:
        torch.set_num_threads(prior)
