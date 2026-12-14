import os
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from chrome_dino.cnn import PARAMETERS, FrameReplay, PixelQNetwork
from chrome_dino.cnn_replay import record
from chrome_dino.cnn_training import PixelTraining
from chrome_dino.config import EpisodeConfig, ExperimentConfig
from chrome_dino.dqn import DQN, DQNConfig, double_dqn_target
from chrome_dino.dqn_training import train
from chrome_dino.evaluation import locked_env
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.pixel_env import FRAME, HISTORY, OFFSETS, STACK, locked_pixel_env, png_frame

NATIVE = pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires pinned Chrome")


def frame(key):
    return np.full(FRAME, key % 256, dtype=np.uint8)


@pytest.mark.parametrize("capacity", (2, 10, 71))
def test_frame_ring_wrap_terminal_and_independent_history(capacity, tmp_path):
    replay = FrameReplay(capacity, 3, 19, tmp_path)
    expected = {}
    histories = {}
    episodes = iter(range(1000))
    for i in range(3):
        replay.reset(i, next(episodes), frame(i))
        histories[i] = deque([i] * HISTORY, maxlen=HISTORY)
    for tick in range(1, 160):
        slot = tick % 3
        previous = [histories[slot][-n - 1] for n in OFFSETS]
        value = tick + 11
        histories[slot].append(value)
        following = [histories[slot][-n - 1] for n in OFFSETS]
        terminal = tick % 7 == 0
        truncated = tick % 11 == 0 and not terminal
        replay.append(slot, frame(value), tick % 3, tick / 100, terminal, truncated)
        expected[(tick - 1) % capacity] = (previous, following)
        if terminal or truncated:
            replay.reset(slot, next(episodes), frame(tick + 73))
            histories[slot] = deque([tick + 73] * HISTORY, maxlen=HISTORY)
        for other in range(3):
            np.testing.assert_array_equal(
                replay.current(other)[:, 0, 0], [histories[other][-n - 1] % 256 for n in OFFSETS]
            )
        for index, pair in expected.items():
            np.testing.assert_array_equal(replay.images(replay.ids[index])[:, :, 0, 0], pair)
    replacement = FrameReplay(capacity, 3, 0)
    replacement.restore(replay.snapshot())
    for predicted, observed in zip(replacement.sample(2), replay.sample(2), strict=True):
        assert torch.equal(predicted, observed)
    del replacement
    replay.close()


def test_network_shape_parameters_optimizer_and_double_target():
    torch.set_num_threads(1)
    config = DQNConfig(algorithm="double_dqn", batch=2)
    agent = DQN(config, 10, network=PixelQNetwork)
    pixels = torch.from_numpy(np.stack([frame(key) for key in range(8)]).reshape(2, *STACK))
    layers = agent.online.activations(pixels)
    assert [tuple(layer.shape) for layer in layers] == [
        (2, 16, 23, 98),
        (2, 32, 11, 48),
        (2, 32, 5, 23),
        (2, 64),
        (2, 3),
    ]
    assert sum(p.numel() for p in agent.online.parameters()) == PARAMETERS
    with pytest.raises(ValueError, match="uint8"):
        agent.online(torch.zeros((2, 27)))
    ring = FrameReplay(2, 1, 2)
    ring.reset(0, 0, frame(30))
    ring.append(0, frame(40), 1, 0.2, False, True)
    ring.reset(0, 1, frame(200))
    ring.append(0, frame(210), 2, -5, True, False)
    batch = ring.sample(2)
    with torch.no_grad():
        selected = agent.online(batch.next_obs).argmax(1, keepdim=True)
        expected = batch.rewards + config.gamma * agent.target(batch.next_obs).gather(
            1, selected
        ).flatten() * (~batch.terminated)
    torch.testing.assert_close(
        double_dqn_target(agent.online, agent.target, batch, config.gamma), expected
    )
    before = agent.online.output.weight.clone()
    metrics = agent.update(batch, measure=True)
    assert agent.updates == 1 and metrics["loss"] >= 0
    assert not torch.equal(before, agent.online.output.weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_policy_matches_cpu():
    cpu = PixelQNetwork().eval()
    gpu = PixelQNetwork().eval().cuda()
    gpu.load_state_dict(cpu.state_dict())
    image = torch.from_numpy(
        np.random.default_rng(4).integers(256, size=(2, *STACK), dtype=np.uint8)
    )
    with torch.inference_mode():
        a, b = cpu(image), gpu(image.cuda()).cpu()
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    assert torch.equal(a.argmax(1), b.argmax(1))


@NATIVE
def test_native_png_numeric_independent_lanes_and_terminal():
    with locked_pixel_env() as first, locked_pixel_env() as other, locked_env() as numeric:
        initial, _ = first.reset(seed=7)
        alt, _ = other.reset(seed=9)
        numeric.reset(seed=7)
        assert first.state == numeric.state
        seen = [initial[-1]]
        for tick in range(1, 400):
            action = 1 if tick < 4 else 2 if tick < 10 else 0
            stack, *result = first.step(action)
            _, *reference = numeric.step(action)
            assert first.state == numeric.state and result == reference
            seen.append(png_frame(numeric.png()))
            np.testing.assert_array_equal(
                stack, np.stack([seen[max(0, tick - age)] for age in OFFSETS])
            )
            if result[1]:
                break
        assert first.state["crashed"]
        assert not np.array_equal(png_frame(first.png(debug=True)), stack[-1])
        assert other.state["tick"] == 0
        np.testing.assert_array_equal(other._observation(), alt)
        other.config = ExperimentConfig(episode=EpisodeConfig(1))
        other.reset(seed=5)
        latest, _, terminated, truncated, _ = other.step(0)
        assert truncated and not terminated
        np.testing.assert_array_equal(latest[-1], png_frame(other.png()))


@NATIVE
def test_native_cnn_checkpoint_resume_and_trace(tmp_path):
    conf = replace(DQNConfig.load(Path("configs/phase5.toml")), capacity=40, warmup=8, batch=2)
    seeds = {
        "initialization": 10,
        "sampling": 2,
        "exploration": 8,
        "hold": 36,
        "environment": list(range(40)),
    }
    path = tmp_path / "run"
    for budget in (16, 24):
        with PixelTraining(path, conf, seeds["sampling"]) as runner:
            train(
                path,
                "test",
                seeds,
                conf,
                budget,
                variant=runner,
                resume=path / "full/0000016.pt" if budget > 16 else None,
            )
    final = torch.load(path / "full/0000024.pt", weights_only=True, map_location="cpu")
    assert final["updates"] == 4 and final["replay"]["total"] == 24
    proof = record(
        tmp_path / "replay", path / "weights/0000024.pt", phase1_seeds()["development"][0]
    )
    assert proof["png_frames"] == proof["tick"] + 1
    with pytest.raises(RuntimeError, match="fault"), locked_pixel_env() as env:
        env.reset(seed=7)
        process, profile = env.backend._process, Path(env.backend._profile.name)
        raise RuntimeError("fault")
    assert process.poll() is not None and not profile.exists()
