from dataclasses import replace

import pytest

from chrome_dino.simulation import (
    ACCELERATION,
    BASE_LAUNCH_SPEED,
    BIRD_CLEARANCES,
    BIRD_OFFSETS,
    DT,
    GRAVITY,
    MAX_SPEED,
    NIGHT_LENGTH,
    NIGHT_PERIOD,
    PIXELS_PER_POINT,
    RUNNER_X,
    SHAPES,
    START_CLEAR_FRAMES,
    START_SPEED,
    WIDTH,
    Box,
    GameState,
    Keys,
    Kind,
    Obstacle,
    Runner,
    Simulator,
)


def trace(seed: int) -> list[GameState]:
    sim = Simulator(seed)
    states = []
    for frame in range(500):
        state = sim.step(Keys(jump=frame % 63 < 13, down=frame % 77 == 42))
        states.append(state)
        if state.crashed:
            break
    return states


def test_deterministic_full_trace():
    assert trace(2871) == trace(2871)


def test_other_seeds_change_obstacles():
    first_spawn = [trace(seed)[START_CLEAR_FRAMES - 1].obstacles[0] for seed in (1, 2, 3)]
    assert len({obstacle.gap for obstacle in first_spawn}) == len(first_spawn)


def test_instances_remain_independent_when_interleaved():
    reference, first, second = Simulator(9), Simulator(9), Simulator(12)
    for frame in range(155):
        second.step(Keys(jump=frame % 37 == 0))
        assert reference.step() == first.step()
    assert first.state.obstacles != second.state.obstacles
    second.reset(9)
    assert second.state == GameState()
    assert first.state.frame == 155


def test_first_jump_follows_fixed_step_equation():
    sim = Simulator(0)
    for tick in range(1, 21):
        state = sim.step(Keys(jump=True))
        t = tick * DT
        assert state.runner.height == pytest.approx(BASE_LAUNCH_SPEED * t - GRAVITY * t * t / 2)
        assert state.runner.velocity == pytest.approx(BASE_LAUNCH_SPEED - GRAVITY * t)


def test_jump_release_caps_apex_and_holding_does_not_repeat():
    heights = []
    for held_frames in (1, 60):
        sim = Simulator(0)
        states = [sim.step(Keys(jump=t < held_frames)) for t in range(60)]
        heights.append(max(state.runner.height for state in states))
        assert states[-1].runner == Runner()
        assert (
            sum(
                state.runner.jumping and state.runner.height < 10 and state.runner.velocity > 0
                for state in states
            )
            == 1
        )
    assert 28 < heights[0] < 55
    assert heights[1] > heights[0] + 28


def test_pressing_down_dives_then_ducks_and_releasing_restores_running():
    sim = Simulator(0)
    for _ in range(8):
        state = sim.step(Keys(jump=True))
    above = state.runner.height
    dive = sim.step(Keys(jump=True, down=True))
    assert dive.runner.diving and dive.runner.velocity < -555
    assert 0 < dive.runner.height < above
    assert not dive.runner.ducking
    for _ in range(15):
        state = sim.step(Keys(down=True))
    assert state.runner.ducking and not state.runner.jumping and not state.runner.diving
    assert len(state.runner.boxes()) == 2
    assert not sim.step().runner.ducking


def test_releasing_down_ends_dive_boost_but_preserves_fall():
    sim = Simulator(0)
    for _ in range(17):
        sim.step(Keys(jump=True))
    descending = sim.step(Keys(down=True)).runner
    released = sim.step().runner
    assert not released.diving
    assert released.velocity == pytest.approx(descending.velocity - GRAVITY * DT)


def test_jump_and_down_pressed_together_on_ground_selects_duck():
    state = Simulator(0).step(Keys(jump=True, down=True))
    assert state.runner.ducking
    assert not state.runner.jumping


def test_speed_integrates_and_caps_without_rendering():
    sim = Simulator(15)
    distance = 0.0
    for frame in range(2000):
        # Isolate speed integration from collisions.
        sim.state = replace(sim.state, obstacles=())
        distance += min(MAX_SPEED, START_SPEED + frame * ACCELERATION * DT) * DT
        state = sim.step()
    assert state.speed == MAX_SPEED
    assert state.distance == pytest.approx(distance)


def test_obstacle_warmup_and_visibility_at_right_edge():
    sim = Simulator(19)
    for _ in range(START_CLEAR_FRAMES - 1):
        assert sim.step().obstacles == ()
    first = sim.step()
    assert first.obstacles[0].x == WIDTH
    assert not list(first.upcoming())
    assert list(sim.step().upcoming())


@pytest.mark.parametrize("speed", [330, 359.9, 360, 379.9, 380, 420, 434.9, 435, 465, 690])
def test_generation_unlocks_and_configuration(speed):
    sim = Simulator(7)
    generated = [sim._spawn(speed) for _ in range(400)]
    assert {o.kind for o in generated} == {kind for kind, s in SHAPES.items() if s.unlock <= speed}
    for kind in {o.kind for o in generated}:
        shape = SHAPES[kind]
        group = [o for o in generated if o.kind == kind]
        assert {o.count for o in group} == ({1, 2} if speed >= shape.pair_at else {1})
        assert all(o.height == shape.height and o.width == shape.width * o.count for o in group)
        if kind == Kind.PTEROSAUR:
            assert {o.clearance for o in group} == set(BIRD_CLEARANCES)
            assert {o.speed_offset for o in group} == set(BIRD_OFFSETS)
        else:
            assert all(o.clearance == o.speed_offset == 0 for o in group)
    for obstacle in generated:
        bias = (obstacle.count - 1) * 32
        assert speed * 0.72 + bias <= obstacle.gap <= speed * 1.12 + bias
    if speed >= 360:
        assert not any(
            a.kind == b.kind == c.kind for a, b, c in zip(generated, generated[1:], generated[2:])
        )


def test_follower_spawns_after_gapped_right_edge():
    speed = 432.0
    sim = Simulator(19)
    obstacle = Obstacle(Kind.SMALL_CACTUS, WIDTH - 26 - 320 + 2 * speed * DT, 0, 1, 0, 320)
    sim.state = GameState(frame=START_CLEAR_FRAMES, speed=speed, obstacles=(obstacle,))
    assert len(sim.step().obstacles) == 1
    state = sim.step()
    assert len(state.obstacles) == 2
    lead, following = state.obstacles
    assert following.x - (lead.x + lead.width) == pytest.approx(lead.gap, abs=1)


@pytest.mark.parametrize(
    ("offset", "overlaps"), [((10, 0), False), ((0, 10), False), ((9.9, 0), True), ((0, 9.9), True)]
)
def test_rectangles_distinguish_touching_from_overlap(offset, overlaps):
    assert Box(0, 0, 10, 10).overlaps(Box(*offset, 10, 10)) is overlaps


def test_collision_and_reset_and_score():
    sim = Simulator(17)
    obstacle = Obstacle(Kind.SMALL_CACTUS, RUNNER_X + 12, 0, 1, 0, 400)
    sim.state = GameState(distance=120, obstacles=(obstacle,))
    state = sim.step()
    assert state.crashed and state.score == 10 and state.distance == 120
    with pytest.raises(RuntimeError, match="reset"):
        sim.step()
    assert sim.reset(17) == GameState()


@pytest.mark.parametrize(
    ("score", "night"),
    [
        (0, False),
        (NIGHT_PERIOD - NIGHT_LENGTH - 1, False),
        (NIGHT_PERIOD - NIGHT_LENGTH, True),
        (NIGHT_PERIOD - 1, True),
        (NIGHT_PERIOD, False),
    ],
)
def test_score_and_day_night_boundaries(score, night):
    state = GameState(distance=score * PIXELS_PER_POINT + PIXELS_PER_POINT - 0.01)
    assert state.score == score
    assert state.night is night


@pytest.mark.parametrize(
    ("clearance", "down", "collision"),
    [
        (0, True, True),
        (17, False, True),
        (17, True, False),
        (53, False, False),
    ],
)
def test_flying_obstacles_have_distinct_lanes(clearance, down, collision):
    sim = Simulator(23)
    obstacle = Obstacle(Kind.PTEROSAUR, RUNNER_X + 10, clearance, 1, 42, 400)
    sim.state = GameState(obstacles=(obstacle,))
    assert sim.step(Keys(down=down)).crashed is collision


def test_checkpoint_json_restores_rng_and_held_inputs(tmp_path):
    original, resumed = Simulator(689), Simulator(99)
    for tick in range(140):
        original.step(Keys(jump=tick >= 130))
    checkpoint = tmp_path / "state.json"
    original.save(checkpoint)
    assert resumed.load(checkpoint) == original.state
    assert resumed.checkpoint() == original.checkpoint()
    for tick in range(200):
        keys = Keys(jump=tick < 3, down=4 <= tick < 40)
        assert resumed.step(keys) == original.step(keys)
        if original.state.crashed:
            break
    assert resumed.checkpoint() == original.checkpoint()
    with pytest.raises(ValueError, match="incompatible"):
        resumed.restore(resumed.checkpoint() | {"format": 2})
