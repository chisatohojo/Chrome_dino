"""Read-only integration checks against the pinned upstream methods."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from chrome_dino.replay import ReplayReader

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reference():
    directory = Path(os.environ.get("CHROMIUM_REFERENCE_DIR", ROOT / "outputs/chromium-reference"))
    node = shutil.which("node")
    if "CHROMIUM_REFERENCE_DIR" not in os.environ and (
        node is None or not (directory / "offline.ts").is_file()
    ):
        pytest.skip("run the documented Node.js reference fetch to enable upstream checks")
    if node is None:
        pytest.fail("Node.js 24 is required for the selected upstream reference")
    result = subprocess.run(
        [node, str(ROOT / "scripts/probe_chromium.mjs"), str(directory), "--traces"],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )
    payload = json.loads(result.stdout)
    assert payload["chromium"] == "0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c"
    assert payload["measurements"]["fps"] == 60
    return payload["measurements"]


@pytest.mark.parametrize(
    ("case", "apex", "ticks"),
    [
        ("hold", 91, 35),
        ("release_1", 91, 35),
        ("release_4", 62, 28),
        ("release_8", 91, 35),
        ("dive_4", 39, 10),
    ],
)
def test_upstream_jump_trace_records_every_tick_and_lands(reference, case, apex, ticks):
    trajectory = reference["jump"][case]
    samples = trajectory["samples"]
    assert len(samples) == ticks + 1 and trajectory["frames"] == ticks
    assert max(point["height_px"] for point in samples) == trajectory["apex_px"] == apex
    assert samples[0]["height_px"] == 0 and samples[0]["jumping"]
    assert samples[0]["velocity_up_px_per_tick"] == pytest.approx(10.6)
    assert samples[-1]["height_px"] == 0 and not samples[-1]["jumping"]
    assert samples[-1]["velocity_up_px_per_tick"] == 0
    assert all(point["jumping"] and point["height_px"] >= 0 for point in samples[:-1])


def test_key_release_and_dive_change_upstream_frame_trace(reference):
    jumps = reference["jump"]
    hold = jumps["hold"]["samples"]
    assert hold == jumps["release_1"]["samples"] == jumps["release_8"]["samples"]
    assert [point["height_px"] for point in hold[:5]] == [0, 11, 21, 30, 39]
    assert jumps["release_4"]["samples"][5]["height_px"] == 44
    assert jumps["dive_4"]["samples"][5]["height_px"] == 36
    assert jumps["dive_4"]["samples"][5]["diving"]


def test_native_js_rounding_matrices_include_signed_zero(reference):
    rows = reference["rounding"]
    assert [row["round"] for row in rows] == [-2, -1, 0, 0, 0, 1, 2, 3]
    assert [row["floor"] for row in rows] == [math.floor(row["x"]) for row in rows]
    assert [row["ceil"] for row in rows] == [math.ceil(row["x"]) for row in rows]
    assert [row["x"] for row in rows if row["roundNegativeZero"]] == [-0.5, -0.1]
    assert next(row["round"] for row in rows if row["x"] == 2.5) != round(2.5)


def test_upstream_speed_cap_score_and_night_over_entire_trace(reference):
    timing = reference["running"]
    samples = timing["samples"]
    assert len(samples) == 10_801 and samples[0] == [6, 0, 0, False]
    assert timing["cappedAtFrame"] == 7_001
    assert samples[7_000][0] < 13
    assert samples[7_001][0] == pytest.approx(13.001)
    assert {row[0] for row in samples[7_001:]} == {samples[7_001][0]}
    assert all(
        score == math.floor(math.ceil(distance) * 0.025 + 0.5) for _, distance, score, _ in samples
    )
    assert timing["transitions"][:2] == [
        {"frame": 3_590, "night": True},
        {"frame": 4_310, "night": False},
    ]
    assert [samples[index][2] for index in (180, 181, 3590)] == [27, 28, 700]


def test_scripted_upstream_draws_cover_spawn_groups_lanes_and_gap(reference):
    samples = reference["obstacle"]
    for kind in ("small", "tall"):
        assert samples[f"{kind}_below_group_threshold"]["group"] == 1
        assert samples[f"{kind}_max_group"]["group"] == 3
    assert samples["bird_locked_retry"]["kind"] == "cactusSmall"
    assert {(b["y"], b["dx"]) for b in samples["bird_lanes"]} == {
        (height, movement) for height in (50, 75, 100) for movement in (7, 9)
    }
    assert samples["repeat_rejected"]["kind"] == "cactusLarge"
    assert samples["tall_max_group"]["gap"] == 896
    assert samples["following_gap"] == 205


def test_upstream_detailed_collision_and_posture_release(reference):
    contact = reference["contact"]
    assert all(posture["edgesPassed"] for posture in contact.values())
    assert contact["run"] == contact["released"]
    assert contact["run"]["boxCount"] == 6 and contact["duck"]["boxCount"] == 1
    assert contact["run"]["collisionOffsets"]["pterodactyl"] > 0
    assert contact["duck"]["collisionOffsets"]["pterodactyl"] == 0
    first, second = reference["collision_order"]
    assert first["calls"] == second["calls"] == ["move", "first"]
    assert first["crashed"] and first["distance"] == 300
    assert not second["crashed"] and second["distance"] == pytest.approx(306)


def test_source_measurements_are_rejected_by_mesa_replay(reference, tmp_path):
    path = tmp_path / "not-a-replay.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible replay header"):
        list(ReplayReader(path).frames())
