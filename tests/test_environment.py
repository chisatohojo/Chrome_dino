from contextlib import closing
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from chrome_dino import ENV_ID, register_env
from chrome_dino.config import EpisodeConfig, ExperimentConfig, Rewards
from chrome_dino.controls import Action
from chrome_dino.env import RunnerEnv, observe
from chrome_dino.simulation import (
    HEIGHT,
    RUNNER_X,
    START_CLEAR_FRAMES,
    WIDTH,
    GameState,
    Kind,
    Obstacle,
)


def test_registered_environment_passes_gymnasium_checker(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    register_env()
    with gym.make(ENV_ID) as env:
        check_env(env.unwrapped)


def test_gymnasium_sync_vector_environment():
    with closing(gym.vector.SyncVectorEnv([RunnerEnv, RunnerEnv])) as env:
        obs, info = env.reset(seed=[4, 5])
        assert obs.shape == (2, 23)
        assert info["score"].tolist() == [0, 0]
        for _ in range(START_CLEAR_FRAMES + 1):
            obs, _, terms, truncs, _ = env.step(np.array([Action.NOOP, Action.NOOP]))
        assert not any(terms | truncs)
        assert np.array_equal(obs[0], obs[1])
        assert env.envs[0].simulator.state != env.envs[1].simulator.state
        obs, *_ = env.step(np.array([Action.JUMP, Action.DUCK]))
        assert obs[:, 3:5].tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_action_mapping_is_held_not_auto_repeat():
    env = RunnerEnv()
    env.reset(seed=1)
    for _ in range(58):
        env.step(Action.JUMP)
    assert not env.simulator.state.runner.jumping
    env.step(Action.NOOP)
    obs, *_ = env.step(Action.JUMP)
    assert obs[3] == 1


def test_observation_excludes_future_rng_gap_and_passed_objects():
    future = Obstacle(Kind.TALL_CACTUS, WIDTH, 0, 1, 0, 390)
    passed = Obstacle(Kind.PTEROSAUR, RUNNER_X - 54, 17, 1, -36, 500)
    first = Obstacle(Kind.SMALL_CACTUS, 330, 0, 2, 0, 550)
    second = Obstacle(Kind.PTEROSAUR, 620, 53, 1, 42, 600)
    third = Obstacle(Kind.TALL_CACTUS, 750, 0, 2, 0, 800)
    state = GameState(obstacles=(passed, first, second, third, future))
    np.testing.assert_array_equal(
        observe(state), observe(replace(state, obstacles=(replace(first, gap=777), second)))
    )
    values = observe(state)
    assert values.dtype == np.float32 and values.shape == (23,)
    assert values[[5, 14]].tolist() == [1, 1]
    assert values[11:14].tolist() == [1, 0, 0]
    assert values[20:23].tolist() == [0, 0, 1]
    assert not np.any(observe(GameState(obstacles=(passed, future)))[5:])


def test_observation_bounds_and_info_through_complete_episode():
    env = RunnerEnv()
    obs, info = env.reset(seed=15)
    assert env.observation_space.contains(obs)
    assert info == {"frame": 0, "score": 0, "distance": 0, "end_reason": None}
    for frame in range(500):
        obs, reward, terminated, truncated, info = env.step(frame // 3 % 3)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert set(info) == {"frame", "score", "distance", "end_reason"}
        if terminated or truncated:
            break
    assert terminated and not truncated and info["end_reason"] == "collision"


def test_limit_and_reward_config_and_reset(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[episode]\nmax_steps=2\n[reward]\nsurvival=1.5\ndistance_per_pixel=0.1\ncollision=-7\n",
        encoding="utf-8",
    )
    env = RunnerEnv(ExperimentConfig.from_toml(path))
    with pytest.raises(gym.error.ResetNeeded):
        env.step(Action.NOOP)
    obs, _ = env.reset(seed=23)
    with pytest.raises(ValueError, match="invalid action"):
        env.step(3)
    _, reward, terminated, truncated, info = env.step(Action.NOOP)
    assert reward == pytest.approx(2.05)
    assert info["score"] == 0 and not terminated and not truncated
    _, _, terminated, truncated, info = env.step(Action.NOOP)
    assert not terminated and truncated and info["end_reason"] == "step_limit"
    with pytest.raises(gym.error.ResetNeeded):
        env.step(Action.NOOP)
    after_reset, _ = env.reset(seed=23)
    np.testing.assert_array_equal(obs, after_reset)


def test_collision_has_priority_over_limit():
    env = RunnerEnv(ExperimentConfig(EpisodeConfig(1), Rewards(collision=-9)))
    env.reset(seed=23)
    cactus = Obstacle(Kind.SMALL_CACTUS, RUNNER_X + 14, 0, 1, 0, 400)
    env.simulator.state = GameState(obstacles=(cactus,))
    _, reward, terminated, truncated, info = env.step(Action.NOOP)
    assert reward == -9 and terminated and not truncated and info["end_reason"] == "collision"


def test_rendering_and_debug_do_not_change_state():
    with RunnerEnv() as headless, RunnerEnv(render_mode="rgb_array", debug=True) as rendered:
        headless.reset(seed=27)
        rendered.reset(seed=27)
        assert headless.render() is None
        for frame in range(270):
            action = frame // 13 % 3
            left, right = headless.step(action), rendered.step(action)
            np.testing.assert_array_equal(left[0], right[0])
            assert left[1:] == right[1:]
            assert headless.simulator.state == rendered.simulator.state
            pixels = rendered.render()
            assert pixels.shape == (HEIGHT, WIDTH, 3) and pixels.dtype == np.uint8
            if right[2]:
                break
        rendered.debug = False
        assert not np.array_equal(pixels, rendered.render())
        assert headless.simulator.checkpoint() == rendered.simulator.checkpoint()


@pytest.mark.parametrize("bad_value", [-1, 0, 2.1, True])
def test_invalid_limit_rejected(bad_value):
    with pytest.raises(ValueError):
        EpisodeConfig(bad_value)
