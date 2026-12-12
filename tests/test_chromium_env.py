import json
import os
import shutil
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from chrome_dino import CHROMIUM_ENV_ID, register_env
from chrome_dino.chromium_env import ChromiumEnv
from chrome_dino.chromium_observation import OBSERVATION_VERSION, observe
from chrome_dino.chromium_replay import record_episode, verify_replay
from chrome_dino.config import EpisodeConfig, ExperimentConfig
from chrome_dino.controls import Action
from chrome_dino.replay import ReplayReader
from chrome_dino.simulation import Keys

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chromium():
    if os.getenv("CHROME_DINO_TEST") != "1":
        pytest.skip("set CHROME_DINO_TEST=1 to run the isolated Chrome integration tests")
    register_env()
    with gym.make(CHROMIUM_ENV_ID) as env:
        env.reset(seed=7)
        yield env.unwrapped


@pytest.fixture(scope="module")
def reference():
    node = shutil.which("node")
    assert node, "Node.js is required for the Chromium trajectory comparison"
    directory = Path(os.environ.get("CHROMIUM_REFERENCE_DIR", ROOT / "outputs/chromium-reference"))
    result = subprocess.run(
        [node, str(ROOT / "scripts/probe_chromium.mjs"), str(directory), "--traces"],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )
    return json.loads(result.stdout)["measurements"]


def test_observation_encodes_held_release_gate_and_signed_relative_x():
    runner = {
        "speed": 6,
        "x": 50,
        "width": 44,
        "height": 31,
        "velocity": 9,
        "jumping": True,
        "ducking": False,
        "diving": False,
        "held": [True, False],
        "reachedMin": True,
    }
    obstacle = {
        "kind": "cactusSmall",
        "x": 92,
        "width": 17,
        "height": 35,
        "altitude": 0,
        "offset": 0,
    }
    state = {**runner, "obstacles": [obstacle, {**obstacle, "x": 600}]}
    observation = observe(state)
    assert observation.shape == (27,) and observation.dtype == np.float32
    assert observation[6:9].tolist() == [1, 0, 1]
    assert observation[10] == pytest.approx(-2 / 600)
    assert not observation[18:].any()
    changed = {**state, "held": [False, False], "reachedMin": False}
    assert observe(changed)[6:9].tolist() == [0, 0, 0]
    farther = {**state, "obstacles": [{**obstacle, "x": 90}]}
    assert observe(farther)[10] == pytest.approx(-4 / 600)


@pytest.mark.parametrize(
    ("case", "switch", "second"),
    [
        ("hold", 100, Action.JUMP),
        ("release_1", 1, Action.NOOP),
        ("release_4", 4, Action.NOOP),
        ("release_8", 8, Action.NOOP),
        ("dive_4", 4, Action.DUCK),
    ],
)
def test_native_jump_matches_every_reference_tick(chromium, reference, case, switch, second):
    chromium.reset(seed=7)
    samples = reference["jump"][case]["samples"]
    for tick, expected in enumerate(samples[1:], 1):
        chromium.step(Action.JUMP if tick <= switch else second)
        actual = chromium.state
        assert actual["height"] == expected["height_px"], (case, tick)
        assert actual["velocity"] == pytest.approx(expected["velocity_up_px_per_tick"], abs=1e-10)
        assert actual["jumping"] is expected["jumping"]
        assert actual["diving"] is expected["diving"]


def test_native_acceleration_score_and_night_match_reference(chromium, reference):
    chromium.reset(seed=7)
    # Disable obstacle generation in this measurement, as in Phase 0.1's speed probe.
    browser = chromium.backend
    browser._call_runner("function () { this.horizon.updateObstacles = () => {}; }")
    expected = reference["running"]["samples"]
    for first in range(1, len(expected), 600):
        count = min(len(expected) - first, 600)
        actual = browser.evaluate(
            f"Array.from({{length:{count}}}, () => {{"
            "const s=chromeDinoResearch.advance([false,false]);"
            "return [s.speed,s.distance,s.score,s.night]})"
        )
        assert np.asarray(actual)[:, :2] == pytest.approx(
            np.asarray(expected[first : first + count])[:, :2],
            abs=1e-8,
        )
        assert [row[2:] for row in actual] == [row[2:] for row in expected[first : first + count]]


def test_scripted_native_obstacle_sequences_match_reference(chromium, reference):
    chromium.reset(seed=7)
    fixtures = {
        "small_below_group_threshold": (3.99, [0, 0.99, 0], []),
        "small_max_group": (4, [0, 0.99, 0], []),
        "tall_max_group": (7, [0.4, 0.99, 0.9999], []),
        "bird_locked_retry": (8.49, [0.9, 0, 0, 0], []),
        "repeat_rejected": (8.5, [0, 0.4, 0, 0], ["cactusSmall", "cactusSmall"]),
    }

    def sample(speed, queue, history):
        return chromium.backend._call_runner(
            """function(speed, values, history) {
              const horizon = this.horizon;
              horizon.obstacles = [];
              horizon.obstacleHistory = history;
              const original = Math.random;
              Math.random = () => {
                if (!values.length) throw new Error("too many random draws");
                return values.shift();
              };
              try {
                horizon.addNewObstacle(speed);
                if (values.length) throw new Error("unused random draws");
                const [obstacle] = horizon.obstacles;
                const start = obstacle.xPos;
                obstacle.update(1000 / 60, speed);
                return {kind: obstacle.typeConfig.type, group: obstacle.size,
                        y: obstacle.yPos, gap: obstacle.gap, dx: start - obstacle.xPos};
              } finally {
                Math.random = original;
              }
            }""",
            speed,
            queue,
            history,
        )

    for label, arguments in fixtures.items():
        assert sample(*arguments) == reference["obstacle"][label]
    birds = [
        sample(8.5, [0.9, 0.99, altitude, direction, 0.5], [])
        for altitude in (0, 0.4, 0.9)
        for direction in (0.2, 0.8)
    ]
    assert birds == reference["obstacle"]["bird_lanes"]


def test_native_detailed_collision_matches_reference_postures(chromium, reference):
    chromium.reset(seed=7)
    for action, posture in ((Action.NOOP, "run"), (Action.DUCK, "duck"), (Action.NOOP, "released")):
        chromium.step(action)
        offsets = chromium.backend._call_runner("""function () {
          const horizon = this.horizon;
          const values = {};
          const original = Math.random;
          try {
            for (const [kind, draws] of [
              ["cactusSmall", [0, 0, 0]], ["cactusLarge", [0.4, 0, 0]],
              ["pterodactyl", [0.9, 0, 0.4, 0.8, 0]],
            ]) {
              horizon.obstacles = [];
              horizon.obstacleHistory = [];
              Math.random = () => draws.shift();
              horizon.addNewObstacle(8.5);
              const [item] = horizon.obstacles;
              assertDraws(draws, kind, item);
              let collisions = 0;
              for (let x = -item.width; x <= this.tRex.config.width; x++) {
                item.xPos = this.tRex.xPos + x;
                if (this.checkForCollision(item, this.tRex)) collisions++;
              }
              values[kind] = collisions;
            }
            return values;
          } finally {
            horizon.obstacles = [];
            horizon.obstacleHistory = [];
            Math.random = original;
          }
          function assertDraws(draws, kind, item) {
            if (draws.length || item.typeConfig.type !== kind) {
              throw new Error("unexpected scripted obstacle");
            }
          }
        }""")
        assert offsets == reference["contact"][posture]["collisionOffsets"]


def test_gymnasium_reset_render_and_time_limit(chromium):
    with gym.make(CHROMIUM_ENV_ID, config=ExperimentConfig(episode=EpisodeConfig(2))) as wrapped:
        env = wrapped.unwrapped
        check_env(env, skip_render_check=True, skip_close_check=True)
        observation, _ = wrapped.reset(seed=7)
        assert env.observation_space.contains(observation)
        assert env.observation_version == OBSERVATION_VERSION
        assert not wrapped.step(Action.DUCK)[3]
        assert env.state["ducking"]
        _, _, terminated, truncated, info = wrapped.step(Action.NOOP)
        assert not terminated and truncated and not env.state["ducking"]
        assert info["end_reason"] == "step_limit"


def test_render_does_not_change_same_seed_native_trajectory(chromium):
    def trace(render):
        chromium.reset(seed=7)
        states = []
        for tick in range(215):
            chromium.step(Action.JUMP if tick < 4 else Action.DUCK if tick < 9 else Action.NOOP)
            if render and tick % 10 == 0:
                assert chromium.png(debug=True).startswith(b"\x89PNG")
            states.append(chromium.state)
        return states

    assert trace(False) == trace(True)


def test_native_spawn_processes_are_independent(chromium):
    vector = gym.vector.AsyncVectorEnv([ChromiumEnv, ChromiumEnv], context="spawn")
    try:
        vector.reset(seed=[7, 7])
        obs, _, _, _, _ = vector.step([Action.JUMP, Action.DUCK])
        assert obs[:, 3:5].tolist() == [[1, 0], [0, 1]]
    finally:
        vector.close()


@pytest.mark.parametrize("snapshots", [False, True])
def test_native_replay_roundtrip_and_format_separation(chromium, tmp_path, snapshots):
    chromium.reset(seed=7)
    path = tmp_path / "native.jsonl"
    with record_episode(path, chromium, snapshots=snapshots) as record:
        for tick in range(20):
            record(Keys(tick < 4, 4 <= tick <= 11))
    frames = tmp_path / "frames" if snapshots else None
    result = verify_replay(path, frames=frames, debug=True)
    assert result["tick"] == 20 and result["reason"] == "user_exit"
    if frames is not None:
        assert len(list(frames.glob("*.png"))) == 21
    with pytest.raises(ValueError, match="incompatible replay header"):
        list(ReplayReader(path).frames())
    path.write_text(
        path.read_text(encoding="utf-8").replace('"seed":7', '"seed":8'), encoding="utf-8"
    )
    # The first 20 ticks precede visible obstacles, so tamper with input as well.
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            '"down":false,"jump":true',
            '"down":true,"jump":false',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="differs|does not match"):
        verify_replay(path)
