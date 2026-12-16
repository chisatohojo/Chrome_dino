from copy import deepcopy

import pytest
from PIL import Image

from chrome_dino.ghost import (
    FADE_TICKS,
    IMPACT_FADE_TICKS,
    Sprites,
    at_tick,
    collisions,
    impact_opacity,
    require_matched,
)
from chrome_dino.ghost_studio import GhostStudio


def timeline():
    out = []
    for tick in range(4):
        out.append(
            {
                "state": {
                    "tick": tick,
                    "score": tick,
                    "speed": 6 + 0.001 * tick,
                    "distance": tick * 6,
                    "night": False,
                    "crashed": False,
                    "obstacles": [
                        {
                            "kind": "pterodactyl",
                            "x": 65 - tick,
                            "width": 46,
                            "height": 40,
                            "altitude": 25,
                            "offset": 0.8,
                        }
                    ],
                },
                "poses": [["sprite", 2, 3, 4, 5, 1]],
            }
        )
    return out


def test_collision_latches_own_counters_but_checks_common_geometry():
    camera = timeline()
    record = deepcopy(camera[:3])
    terminal = record[-1]["state"]
    terminal["crashed"] = True
    for key in ("speed", "distance", "score"):
        terminal[key] = record[-2]["state"][key]
    assert require_matched(camera, record) == 1
    terminal["obstacles"][0]["altitude"] += 1
    with pytest.raises(ValueError, match="collision geometry"):
        require_matched(camera, record)


@pytest.mark.parametrize("field,value", [("night", True), ("speed", 7), ("obstacles", [])])
def test_live_disagreement_cannot_show_in_the_same_background(field, value):
    camera = timeline()
    record = deepcopy(camera)
    record[1]["state"][field] = value
    with pytest.raises(ValueError, match=f"tick 1: {field}"):
        require_matched(camera, record)


def test_frames_outside_the_camera_are_rejected():
    with pytest.raises(ValueError, match="background coverage"):
        require_matched(timeline()[:2], timeline())


def test_fading_uses_the_actual_terminal_pose_and_ends_at_eighteen_ticks():
    record = timeline()
    record[-1]["state"]["crashed"] = True
    assert at_tick(record, 2, 0.4).frame is record[2]
    assert at_tick(record, 3 + FADE_TICKS // 2, 0.4).frame is record[3]
    assert at_tick(record, 3 + FADE_TICKS // 2, 0.4).opacity == pytest.approx(0.2)
    assert at_tick(record, 3 + FADE_TICKS, 0.4) is None


def test_native_canvas_compositing_preserves_the_pose_coordinates_and_alpha(tmp_path):
    sprite = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    sprite.putpixel((1, 0), (10, 50, 80, 255))
    sprite.save(tmp_path / "sprite.png")
    outside = (100, 110, 120, 255)
    canvas = Image.new("RGBA", (6, 8), outside)
    Sprites(tmp_path).paint(canvas, [["sprite", 3, 4, 2, 2, 1]], color="#00ffcc", opacity=0.5)
    assert canvas.getpixel((3, 4)) == outside
    assert canvas.getpixel((4, 4)) == (50, 183, 162, 255)
    assert canvas.getpixel((4, 5)) == outside


def collision_actor(x=2, y=3, tick=3):
    rows = timeline()[: tick + 1]
    rows[-1]["state"]["crashed"] = True
    rows[-1]["poses"] = [["sprite", x, y, 4, 5, 1]]
    return {"ticks": tick, "reason": "collision", "step": 0}, rows


def test_simultaneous_nearby_collisions_share_a_marker_but_distant_poses_keep_their_location():
    group = {
        "first": collision_actor(10, 13),
        "second": collision_actor(12, 13),
        "airborne": collision_actor(10, 70),
        "previous": collision_actor(10, 13, tick=2),
    }
    found = collisions(group)
    assert found[3].count == 3
    assert found[3].markers == ((13, 15.5), (12, 72.5))
    assert found[2].count == 1


def test_impact_fades_terminal_pose_without_delaying_survivor_count_or_focus(tmp_path):
    falling = collision_actor()
    survivor = {"ticks": 3, "reason": "production_limit", "step": 1}, timeline()
    studio = GhostStudio(
        {"impact": True, "focus": [[0, "falling"]]},
        tmp_path,
        timeline(),
        {"falling": falling, "survivor": survivor},
        tmp_path,
    )
    assert studio.alive(2) == (True, True)
    assert studio.alive(3) == (False, True)
    assert studio.focus(3, studio.alive(3)) == 1
    collision = studio.pose(0, 3, 1)
    assert collision.frame is falling[1][-1] and collision.opacity == pytest.approx(0.92)
    assert studio.pose(0, 3 + IMPACT_FADE_TICKS - 1, 1) is not None
    assert studio.pose(0, 3 + IMPACT_FADE_TICKS, 1) is None
    assert impact_opacity(8) < impact_opacity(12)
