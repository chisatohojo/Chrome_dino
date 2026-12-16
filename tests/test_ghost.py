from copy import deepcopy

import pytest
from PIL import Image

from chrome_dino.ghost import FADE_TICKS, Sprites, at_tick, require_matched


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
