import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chrome_dino.dqn import DQN, Batch, DQNConfig, QNetwork, Replay, choose, dqn_target
from chrome_dino.dqn_evaluation import load_weights, network_frame, record_network, verify_network
from chrome_dino.dqn_seeds import prepare_training
from chrome_dino.dqn_training import ChromeBatch, append_transitions, save_immutable, train
from chrome_dino.evaluation_seeds import check_distinct


@pytest.fixture(autouse=True)
def torch_threads():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


def batch():
    return Batch(
        torch.ones((2, 27)),
        torch.tensor([0, 1]),
        torch.tensor([2.0, 3.0]),
        torch.full((2, 27), 0.5),
        torch.tensor([True, False]),
        torch.tensor([False, True]),
    )


def test_q_values_activations_and_6147_parameters():
    model = QNetwork().eval()
    assert sum(p.numel() for p in model.parameters()) == 6147
    assert [a.shape for a in model.activations(torch.zeros((2, 27)))] == [(2, 64), (2, 64), (2, 3)]
    assert tuple(map(len, network_frame(model, np.zeros(27, dtype=np.float32)))) == (64, 64, 3)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(-2)
    assert torch.equal(model(torch.ones((1, 27))), torch.tensor([[-2.0, -2.0, -2.0]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_and_cuda_inference_agree():
    model = QNetwork().eval()
    gpu = QNetwork().eval().cuda()
    gpu.load_state_dict(model.state_dict())
    cpu_obs = torch.arange(54).view(2, 27).float() / 54
    with torch.inference_mode():
        torch.testing.assert_close(model(cpu_obs), gpu(cpu_obs.cuda()).cpu(), atol=1e-5, rtol=1e-5)


def test_epsilon_and_exact_greedy_action():
    cfg = DQNConfig()
    assert cfg.epsilon(10_000) == 1
    assert cfg.epsilon(510_000) == pytest.approx(0.05)
    assert cfg.epsilon(800_000) == cfg.epsilon(510_000)
    model = QNetwork()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor([0.0, 1.0, 2.0]))
    obs = np.zeros((40, 27), dtype=np.float32)
    first, flags = choose(model, obs, 1.0, np.random.default_rng(123))
    assert flags.all() and set(first) == {0, 1, 2}
    np.testing.assert_array_equal(first, choose(model, obs, 1.0, np.random.default_rng(123))[0])
    greedy, flags = choose(model, obs, 0.0, np.random.default_rng(123))
    assert not flags.any() and set(greedy) == {2}


def test_dqn_target_uses_target_max_and_masks_only_collision():
    model = QNetwork()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor([1.0, 7.0, 2.0]))
    target = dqn_target(model, batch(), 0.5)
    torch.testing.assert_close(target, torch.tensor([2.0, 6.5]))
    assert not target.requires_grad


def test_optimizer_changes_online_then_hard_syncs_target():
    agent = DQN(DQNConfig(target_every=2), 39)
    original = [param.detach().clone() for param in agent.online.parameters()]
    agent.update(batch())
    assert any(not torch.equal(old, new) for old, new in zip(original, agent.online.parameters()))
    assert all(torch.equal(old, new) for old, new in zip(original, agent.target.parameters()))
    assert all(param.grad is None for param in agent.target.parameters())
    agent.update(batch())
    assert agent.updates == 2
    assert all(
        torch.equal(o, t) for o, t in zip(agent.online.parameters(), agent.target.parameters())
    )


def test_ring_buffer_wraparound_and_random_state_restore():
    replay = Replay(3, 23)
    obs = np.full(27, 0.75, dtype=np.float32)
    for i in range(5):
        replay.append(obs, i % 3, float(i), obs, False, i == 4)
    assert replay.size == 3 and replay.cursor == 2
    assert set(replay.arrays["rewards"]) == {2.0, 3.0, 4.0}
    restored = Replay(3, 99)
    restored.restore(replay.snapshot())
    for left, right in zip(replay.sample(3), restored.sample(3)):
        torch.testing.assert_close(left, right)
    assert replay.arrays["truncated"][1] and not replay.arrays["terminated"][1]


@pytest.mark.parametrize("action", [-1, 3, 1.5, True])
def test_invalid_actions_are_rejected(action):
    replay = Replay(3, 23)
    obs = np.zeros(27, dtype=np.float32)
    with pytest.raises((TypeError, ValueError), match="action"):
        replay.append(obs, action, 1, obs, False, False)
    assert replay.size == 0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_transition_is_rejected(value):
    replay = Replay(3, 23)
    obs = np.zeros(27, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        replay.append(obs, 1, value, obs, False, False)
    with pytest.raises(ValueError, match="non-finite"):
        replay.append(obs, 1, 0.0, obs + value, False, False)


def test_parallel_replies_keep_terminal_observation_before_any_reset():
    replay = Replay(3, 83)
    start = np.full((2, 27), 0.1, dtype=np.float32)
    terminal = np.full(27, 0.9, dtype=np.float32)
    continuing = np.full(27, 0.6, dtype=np.float32)
    append_transitions(
        replay,
        start,
        [0, 2],
        [
            (terminal, 0.1, False, True, {}),
            (continuing, 0.2, False, False, {}),
        ],
    )
    terminal[:] = 0.0  # A later browser reset cannot overwrite the copied observation.
    np.testing.assert_array_equal(replay.arrays["next_obs"][0], np.float32(0.9))
    assert replay.arrays["truncated"][0] and not replay.arrays["terminated"][0]


def test_training_reservations_exclude_all_evaluation_sets(tmp_path, monkeypatch):
    from chrome_dino import dqn_seeds
    from chrome_dino.evaluation_seeds import phase1_seeds

    monkeypatch.setattr(dqn_seeds, "RUNS", {"smoke": 8, "DQN-A": 8, "DQN-B": 8, "DQN-C": 8})
    vault, plan = tmp_path / "private.json", tmp_path / "plan.json"
    prepare_training(vault, plan)
    private = json.loads(vault.read_text())
    public = plan.read_text()
    assert private["salt"] not in public
    reserved = []
    for run in json.loads(public)["runs"].values():
        reserved.extend(run["environment"])
        assert len({run["sampling"], run["initialization"], run["exploration"]}) == 3
    check_distinct(
        [
            *reserved,
            *private["final"],
            *phase1_seeds()["development"],
            *phase1_seeds()["validation"],
        ]
    )


def test_checkpoint_is_immutable_and_evaluation_keeps_weights(tmp_path):
    from chrome_dino import CHROMIUM_ENV_VERSION
    from chrome_dino.chromium_observation import OBSERVATION_VERSION
    from chrome_dino.evaluation import EXPECTED_BUILD

    model = QNetwork()
    manifest = {
        "browser": EXPECTED_BUILD,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation": OBSERVATION_VERSION,
    }
    destination = tmp_path / "weights.pt"
    assert (
        save_immutable(destination, {"manifest": manifest, "online": model.state_dict()})
        == destination
    )
    unchanged = destination.read_bytes()
    assert save_immutable(destination, {"sibling": True}) != destination
    loaded, _ = load_weights(destination)
    before = [p.clone() for p in loaded.parameters()]
    network_frame(loaded, np.zeros(27, dtype=np.float32))
    assert unchanged == destination.read_bytes()
    assert all(torch.equal(a, b) for a, b in zip(before, loaded.parameters()))


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_resume_active_chrome_episodes_matches_uninterrupted(tmp_path):
    config = DQNConfig(warmup=8, batch=8, capacity=64, target_every=2)
    seed_spec = {
        "environment": [41, 42, 43, 44],
        "initialization": 51,
        "exploration": 52,
        "sampling": 53,
    }
    staged, continuous = tmp_path / "staged", tmp_path / "continuous"
    train(staged, "test", seed_spec, config, 20)
    train(staged, "test", seed_spec, config, 48, resume=staged / "full" / "0000020.pt")
    train(continuous, "test", seed_spec, config, 48)
    first, second = (
        torch.load(root / "full" / "0000048.pt", weights_only=True) for root in (staged, continuous)
    )
    assert first["states"] == second["states"]
    assert first["episodes"] == second["episodes"]
    assert first["updates"] == second["updates"] == 10
    for key, value in first["online"].items():
        torch.testing.assert_close(value, second["online"][key], atol=0, rtol=0)
    for key, value in first["replay"]["arrays"].items():
        torch.testing.assert_close(value, second["replay"]["arrays"][key], atol=0, rtol=0)


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_batch_abnormal_exit_releases_chrome():
    browser = ChromeBatch(1)
    with pytest.raises(RuntimeError, match="injected"), browser:
        env = browser.envs[0]
        env.reset(seed=25)
        process = env.backend._process
        profile = Path(env.backend._profile.name)
        raise RuntimeError("injected collector failure")
    assert process.poll() is not None
    assert not profile.exists()


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_nn_trace_uses_pre_action_observation_and_detects_misalignment(tmp_path):
    from chrome_dino import CHROMIUM_ENV_VERSION
    from chrome_dino.chromium_observation import OBSERVATION_VERSION
    from chrome_dino.evaluation import EXPECTED_BUILD

    model = QNetwork()
    weights = save_immutable(
        tmp_path / "weights.pt",
        {
            "manifest": {
                "browser": EXPECTED_BUILD,
                "environment_version": CHROMIUM_ENV_VERSION,
                "observation": OBSERVATION_VERSION,
                "experiment": "trace-test",
            },
            "step": 0,
            "online": model.state_dict(),
        },
    )
    trace = tmp_path / "trace"
    result = record_network(trace, weights, 7, epsilon=1.0)
    assert result["tick"] > 0
    file = trace / "nn.jsonl"
    rows = file.read_text(encoding="utf-8").splitlines()
    frame = json.loads(rows[1])
    assert frame["frame"] == 0 and frame["next_frame"] == 1 and frame["exploratory"]
    rows[1] = json.dumps({**frame, "frame": 1})
    file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="misaligned"):
        verify_network(trace, weights)
