from dataclasses import replace

import numpy as np
import pytest

from chrome_dino.config import ExperimentConfig
from chrome_dino.controls import ACTION_KEYS, Action
from chrome_dino.env import observe
from chrome_dino.simulation import (
    MAX_SPEED,
    RUNNER_X,
    WIDTH,
    GameState,
    Kind,
    Obstacle,
    Simulator,
)


def test_previous_held_action_disambiguates_equal_mesa_observations():
    held, released = Simulator(0), Simulator(0)
    for frame in range(40):
        held.step(ACTION_KEYS[Action.JUMP])
        released.step(ACTION_KEYS[Action.JUMP if frame < 24 else Action.NOOP])
    assert held.state == released.state
    np.testing.assert_array_equal(observe(held.state), observe(released.state))
    assert not held.step(ACTION_KEYS[Action.JUMP]).runner.jumping
    assert released.step(ACTION_KEYS[Action.JUMP]).runner.jumping


def test_zero_gap_clipping_aliases_visible_obstacles_in_distinct_positions():
    obstacle = Obstacle(Kind.PTEROSAUR, RUNNER_X + 3, 17, 1, 42, 430)
    first = GameState(obstacles=(obstacle,))
    second = GameState(obstacles=(replace(obstacle, x=RUNNER_X + 35),))
    np.testing.assert_array_equal(observe(first), observe(second))
    assert observe(first)[5:7].tolist() == [1.0, 0.0]


def test_demo_observation_has_no_pending_obstacle_or_gap():
    candidate = Obstacle(Kind.SMALL_CACTUS, WIDTH, 0, 1, 0, 440)
    np.testing.assert_array_equal(observe(GameState()), observe(GameState(obstacles=(candidate,))))
    visible = replace(candidate, x=WIDTH - 1)
    np.testing.assert_array_equal(
        observe(GameState(obstacles=(visible,))),
        observe(GameState(obstacles=(replace(visible, gap=900),))),
    )


@pytest.mark.parametrize(
    ("kind", "clearance", "count", "speed", "offset", "x", "action"),
    [
        (Kind.SMALL_CACTUS, 0, 2, 480, 0, 225, Action.JUMP),
        (Kind.TALL_CACTUS, 0, 2, MAX_SPEED, 0, 270, Action.JUMP),
        (Kind.PTEROSAUR, 0, 1, 480, 42, 225, Action.JUMP),
        (Kind.PTEROSAUR, 17, 1, 480, 42, 225, Action.DUCK),
        (Kind.PTEROSAUR, 53, 1, 480, -36, 225, Action.NOOP),
    ],
)
def test_representative_mesa_obstacles_can_be_passed(
    kind, clearance, count, speed, offset, x, action
):
    sim = Simulator(0)
    obstacle = Obstacle(kind, x, clearance, count, offset, 400)
    sim.state = GameState(speed=speed, obstacles=(obstacle,))
    for _ in range(70):
        state = sim.step(ACTION_KEYS[action])
        assert not state.crashed
        if not list(state.upcoming()):
            break
    else:
        pytest.fail("obstacle did not pass the runner within the fixture window")


def test_mesa_default_limit_leaves_time_at_maximum_speed():
    sim = Simulator(0)
    while sim.state.speed < MAX_SPEED:
        sim.state = replace(sim.state, obstacles=())
        sim.step()
    assert sim.state.frame == 1800
    assert ExperimentConfig().episode.max_steps - sim.state.frame > 16_000
