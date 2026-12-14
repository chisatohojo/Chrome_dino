import json
from copy import deepcopy
from pathlib import Path
from sqlite3 import IntegrityError

import pytest

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault
from chrome_dino.final_evaluation import (
    LIMIT,
    EpisodeMetrics,
    bootstrap_indices,
    commit_episode,
    course_id,
    ledger,
    paired,
    policy_rows,
    speed_band,
    summarize,
    unique_policies,
    written_courses,
)


@pytest.mark.parametrize("speed,band", [(6, 0), (7, 1), (8.499, 1), (8.5, 2), (10, 3), (13, 4)])
def test_phase6_speed_boundaries(speed, band):
    assert speed_band(speed) == band


def test_freeze_deduplicates_only_equal_execution_identity():
    first = {
        "id": "CNN-D/1000000/selected",
        "sha256": "abc",
        "observation": "pixel",
        "inference": {"device": "cpu", "workers": 2},
        "evaluation": {"cap": LIMIT},
    }
    rows = [first]
    for label, edits in (
        ("end", {}),
        ("different-observation", {"observation": "numeric"}),
        ("different-inference", {"inference": {"device": "cuda", "workers": 2}}),
        ("different-cap", {"evaluation": {"cap": 1000}}),
    ):
        rows.append({**deepcopy(first), **edits, "id": label})
    assert len(unique_policies(rows)) == 4
    assert rows[0]["policy"] == rows[1]["policy"]
    assert rows[1]["representative"] == first["id"]
    with pytest.raises(ValueError, match="duplicate candidate"):
        unique_policies([first, deepcopy(first)])


def test_episode_ledger_survives_reopen_and_rejects_duplicates(tmp_path):
    path = tmp_path / "final.sqlite3"
    with ledger(path, "freeze") as database:
        commit_episode(database, "policy", 0, {"course": "F001", "score": 41})
        with pytest.raises(ValueError, match="holdout slot"):
            commit_episode(database, "policy", 128, {"course": "F001"})
    with ledger(path, "freeze") as database:
        assert written_courses(database, "policy") == {0}
        assert policy_rows(database, "policy") == [{"course": "F001", "score": 41}]
        with pytest.raises(IntegrityError):
            commit_episode(database, "policy", 0, {"course": "F001", "score": 999})
        commit_episode(database, "policy", 127, {"course": "F128", "score": 600})
        assert written_courses(database, "policy") == {0, 127}
    with pytest.raises(ValueError, match="another freeze"), ledger(path, "different"):
        pass


def test_paired_course_identity_counts_and_deterministic_intervals():
    left = [{"course": course_id(i), "score": s} for i, s in enumerate((10, 20, 30, 40))]
    right = [{"course": course_id(i), "score": s} for i, s in enumerate((15, 20, 26, 53))]
    a = paired(left, right, bootstrap_indices(count=4, draws=1000))
    assert a == paired(left, right, bootstrap_indices(count=4, draws=1000))
    assert (a["wins"], a["ties"], a["losses"]) == (2, 1, 1)
    assert a["deltas"] == [5, 0, -4, 13]
    assert a["median"] == 2.5 and a["mean"] == 3.5
    with pytest.raises(ValueError, match="same ordered"):
        paired(left, right[::-1], bootstrap_indices(count=4, draws=10))


def state(tick, *, night=False, speed=6, obstacles=(), crashed=False):
    return {
        "tick": tick,
        "x": 50,
        "width": 44,
        "speed": speed,
        "night": night,
        "jumping": False,
        "ducking": False,
        "diving": False,
        "height": 0,
        "obstacles": list(obstacles),
        "crashed": crashed,
        "score": tick,
    }


def test_native_diagnostics_count_approach_context_and_censoring():
    bird = {"kind": "pterodactyl", "x": 190, "width": 46, "altitude": 25}
    before = state(0, speed=8.5, obstacles=(bird,))
    episode = EpisodeMetrics(0, before)
    after = state(1, speed=8.5, night=True, obstacles=({**bird, "x": 177},))
    crash = state(2, speed=8.5, night=True, obstacles=({**bird, "x": 175},), crashed=True)
    episode.step(0, 0.01, before, after)
    episode.step(1, -5, after, crash)
    row = episode.finish(crash, "collision")
    assert row["course"] == "F001" and row["first_night"] == 1
    assert row["encounters"] == [["pterodactyl", 25, 2, False, "estimated_collision", 1]]
    assert row["night_collision"] and row["speed_ticks"] == [0, 0, 2, 0, 0]
    summary = summarize([row])
    assert summary["night_reach_rate"] == 1
    assert summary["light"]["night"]["encounters"] == 0
    assert summary["light"]["night"]["collisions"] == 1
    assert summary["light"]["day"]["collisions_per_minute"] is None
    assert summary["bird_altitudes"]["25"]["estimated_collisions"] == 1
    assert summary["obstacles"]["cactusSmall"]["pass_rate_resolved"] is None
    assert summary["limit_rate"] == 0
    with pytest.raises(ValueError, match="endpoint"):
        episode.finish(crash, "step_limit")
    capped = EpisodeMetrics(1, state(0))
    capped.episode.actions = [0] * LIMIT
    assert capped.finish(state(LIMIT), "step_limit")["collision_estimate"] is None


def test_holdout_vault_fixture_is_separate_from_public_seeds(tmp_path):
    vault = tmp_path / "artificial-vault.json"
    first = prepare_vault(vault)
    assert first["final_count"] == 128 and first["phase1"] == phase1_seeds()
    assert "final" not in first and "salt" not in first
    assert prepare_vault(vault) == first
    with pytest.raises(ValueError, match="duplicate"):
        check_distinct([derive("development", 0), derive("development", 0)])


def test_completed_phase6_ledger_requires_all_128_trials(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from phase6_collect import read_final

    save_json(tmp_path / "frozen.json", {"candidates": [{"id": "example", "policy": "only"}]})
    commitment = digest_file(tmp_path / "frozen.json")
    save_json(
        tmp_path / "evaluated.json",
        {"freeze_sha256": commitment, "episodes": 128, "final_count": 128},
    )
    frozen = {
        "estimate": {"episodes": 128},
        "candidates": [{"id": "chosen", "policy": "only"}, {"id": "end", "policy": "only"}],
    }
    with ledger(tmp_path / "episodes.sqlite3", commitment) as database:
        for i in range(127):
            commit_episode(database, "only", i, {"course": course_id(i)})
        with pytest.raises(ValueError, match="incomplete holdout"):
            read_final(tmp_path, frozen)
        commit_episode(database, "only", 127, {"course": "F128"})
    assert list(read_final(tmp_path, frozen)) == ["only"]


def test_video_index_keeps_model_digest_and_relative_material_paths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from phase6_materials import video_assets

    root = tmp_path / "phase6"
    source = tmp_path / "phase5"
    shot = source / "growth/CNN-D/0000000"
    (shot / "png").mkdir(parents=True)
    (shot / "png/frame_00000000.png").write_bytes(b"fixture")
    model = source / "CNN-D/weights/0000000.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture-model")
    digest = digest_file(model)
    path = model.relative_to(tmp_path).as_posix()
    (shot / "replay.jsonl").write_text(
        '{"fps":60,"snapshots":true,"seed":9876}\n'
        '{"record":"end","score":11,"reason":"collision","tick":1}\n',
        encoding="utf-8",
    )
    (shot / "trace.jsonl").write_text(
        json.dumps({"weights_sha256": digest, "phase": "CNN-D", "checkpoint_step": 0}) + "\n",
        encoding="utf-8",
    )
    save_json(shot / "verified.json", {"png_frames": 1})
    save_json(tmp_path / "phase1-eval/representatives/index.json", {})
    save_json(root / "archive-inventory.json", [{"sha256": digest, "path": path}])
    candidate = {
        "id": "example",
        "name": "CNN-D",
        "sha256": digest,
        "path": path,
        "role": "selected",
    }
    published = video_assets(root, {"candidates": [candidate], "video_candidates": [candidate]})
    replay = published["assets"][0]
    assert replay["model_path"] == path and replay["model_sha256"] == digest
    assert replay["saved_png_frames"] == 1 and replay["verified_ticks"] == 1
    assert published["registered_candidates"][0]["matching_existing_replays"] == [replay["replay"]]
    assert "seed" not in replay
