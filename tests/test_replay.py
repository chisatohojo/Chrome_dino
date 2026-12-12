import json

import pygame as pg
import pytest

from chrome_dino.cli import main
from chrome_dino.config import EpisodeConfig, ExperimentConfig
from chrome_dino.controls import ACTION_KEYS, Action
from chrome_dino.replay import ReplayMetadata, ReplayReader, ReplayWriter, export_png_frames
from chrome_dino.simulation import HEIGHT, WIDTH, GameState, Keys, Simulator


@pytest.mark.parametrize("mode", ["agent", "keyboard"])
@pytest.mark.parametrize("snapshots", [False, True])
def test_every_recorded_state_matches_playback(tmp_path, mode, snapshots):
    config = ExperimentConfig(episode=EpisodeConfig(210))
    metadata = ReplayMetadata("test-replay", 213, config, mode, snapshots, initial_high_score=15)
    sim = Simulator(metadata.seed)
    file = tmp_path / "session.jsonl"
    states, actions = [sim.state], [None]
    with ReplayWriter(file, metadata) as record:
        for frame in range(config.episode.max_steps):
            if mode == "agent":
                action = Action(frame // 5 % 3)
                keys = ACTION_KEYS[action]
            else:
                keys = action = Keys(jump=frame % 70 < 21, down=frame % 70 == 15)
            states.append(sim.step(keys))
            actions.append(action)
            record.append(action, sim.state)
        record.finish("step_limit")
    reader = ReplayReader(file)
    played = list(reader.frames())
    assert [frame.state for frame in played] == states
    assert [frame.action for frame in played] == actions
    assert played[0].high_score == 15 and played[-1].high_score == states[-1].score
    assert reader.metadata == metadata and reader.reason == "step_limit"
    assert reader.reward_total == pytest.approx(
        210 * config.reward.survival + states[-1].distance * config.reward.distance_per_pixel
    )
    step = json.loads(file.read_text(encoding="utf-8").splitlines()[1])
    assert ("state" in step and "score" in step) is snapshots


def test_actions_only_collision_replays_and_cli_verifies(tmp_path, capsys):
    file = tmp_path / "collision.jsonl"
    sim = Simulator(3)
    metadata = ReplayMetadata("collision", 3, ExperimentConfig(), "agent", False)
    with ReplayWriter(file, metadata) as record:
        while not sim.state.crashed:
            record.append(Action.NOOP, sim.step())
        record.finish("collision")
    main(["replay", str(file)])
    result = json.loads(capsys.readouterr().out)
    assert result["experiment_id"] == "collision"
    assert result["frames"] == sim.state.frame + 1 and result["fps"] == 60
    assert result["end_reason"] == "collision"
    assert result["reward_total"] == pytest.approx(
        (sim.state.frame - 1) * metadata.config.reward.survival
        + sim.state.distance * metadata.config.reward.distance_per_pixel
        + metadata.config.reward.collision
    )


def test_png_export_and_invalid_replay_leaves_no_output(tmp_path):
    file = tmp_path / "episode.jsonl"
    config = ExperimentConfig(episode=EpisodeConfig(2))
    sim = Simulator(5)
    with ReplayWriter(file, ReplayMetadata("frames", 5, config, "agent", True)) as record:
        record.append(Action.NOOP, sim.step())
        record.append(Action.JUMP, sim.step(Keys(jump=True)))
        record.finish("step_limit")
    frames = tmp_path / "frames"
    assert export_png_frames(ReplayReader(file), frames, debug=True) == 3
    assert sorted(p.name for p in frames.iterdir()) == [
        "frame_00000000.png",
        "frame_00000001.png",
        "frame_00000002.png",
    ]
    assert pg.image.load(str(frames / "frame_00000002.png")).get_size() == (WIDTH, HEIGHT)
    with pytest.raises(FileExistsError):
        export_png_frames(ReplayReader(file), frames)
    lines = file.read_text(encoding="utf-8").splitlines()
    file.write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing replay footer"):
        export_png_frames(ReplayReader(file), tmp_path / "invalid-frames")
    assert not (tmp_path / "invalid-frames").exists()


def test_replay_detects_changed_action_and_bad_environment(tmp_path):
    file = tmp_path / "bad.jsonl"
    metadata = ReplayMetadata("corruption", 8, ExperimentConfig(), "agent", False)
    sim = Simulator(metadata.seed)
    with ReplayWriter(file, metadata) as record:
        record.append(Action.NOOP, sim.step())
        record.finish("user_exit")
    lines = file.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"action":0', '"action":1')
    file.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="footer"):
        list(ReplayReader(file).frames())
    header = json.loads(lines[0]) | {"environment": "unsupported"}
    file.write_text("\n".join([json.dumps(header), *lines[1:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        list(ReplayReader(file).frames())


def test_writer_does_not_publish_incomplete_or_overwrite_existing_replay(tmp_path):
    file = tmp_path / "episode.jsonl"
    metadata = ReplayMetadata("atomic", 1, ExperimentConfig(), "agent", False)
    with ReplayWriter(file, metadata) as record, pytest.raises(ValueError, match="order"):
        record.append(Action.NOOP, GameState(frame=2))
    assert not list(tmp_path.iterdir())
    with ReplayWriter(file, metadata) as record:
        record.finish("user_exit")
    contents = file.read_bytes()
    with pytest.raises(FileExistsError), ReplayWriter(file, metadata):
        pytest.fail("an existing recording should be preserved")
    assert file.read_bytes() == contents


def test_keyboard_cli_handles_press_release_debug_capture_and_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    events = iter(
        [
            [pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE)],
            [
                pg.event.Event(pg.KEYUP, key=pg.K_SPACE),
                pg.event.Event(pg.KEYDOWN, key=pg.K_F1),
                pg.event.Event(pg.KEYDOWN, key=pg.K_F12),
            ],
            [pg.event.Event(pg.KEYDOWN, key=pg.K_DOWN)],
            [pg.event.Event(pg.KEYUP, key=pg.K_DOWN)],
            [pg.event.Event(pg.QUIT)],
        ]
    )
    times = iter([0.0, 0.0, 0.017, 0.034, 0.051, 0.068])
    monkeypatch.setattr(pg.event, "get", lambda: next(events))
    monkeypatch.setattr("chrome_dino.cli.perf_counter", lambda: next(times))
    file, screenshots = tmp_path / "keys.jsonl", tmp_path / "screenshots"
    main(["play", "--seed", "2", "--record", str(file), "--screenshots", str(screenshots)])
    reader = ReplayReader(file)
    frames = list(reader.frames())
    assert [frame.action for frame in frames] == [
        None,
        Keys(jump=True),
        Keys(down=True),
        Keys(),
    ]
    assert frames[1].state.runner.jumping
    assert frames[2].state.runner.diving or frames[2].state.runner.ducking
    assert reader.reason == "user_exit"
    assert len(list(screenshots.glob("*debug.png"))) == 1
