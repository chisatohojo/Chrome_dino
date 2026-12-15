import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from chrome_dino.cinema_final import chapter_rows, documentary, subtitles, timecode
from chrome_dino.cinema_sound import render_sound, sound_events
from chrome_dino.genetic_training import read


def test_final_documentary_chapters_and_subtitles_share_the_video_clock():
    config = read(Path("configs/cinema/final.json"))
    # Test metadata only. Production validates real source extents with the audited asset catalog.
    asset_names = {
        t["asset"]
        for ch in config["chapters"]
        for scene in ch["shots"]
        for t in scene.get("tracks", [])
    }
    media = {name: {"verified_ticks": 18000, "first_night_tick": 3590} for name in asset_names}
    shots = documentary(config, media)
    chapters = chapter_rows(shots)
    assert [row["frame"] // 60 for row in chapters] == [0, 20, 60, 150, 270, 340, 440, 510, 580]
    assert shots[-1].stop == chapters[-1]["end"] == 36000
    assert "00:09:48,000 --> 00:10:00,000" in subtitles(shots)
    assert timecode(1) == "00:00:00,017"
    assert timecode(2) == "00:00:00,033"


def test_documentary_requires_explicit_readable_subtitles():
    config = {
        "chapters": [
            {
                "id": "intro",
                "title": "Intro",
                "shots": [
                    {
                        "id": "short",
                        "layout": "title",
                        "title": "short",
                        "subtitle": "abc",
                        "seconds": 2,
                    },
                ],
            }
        ]
    }
    with pytest.raises(ValueError, match="at least three seconds"):
        documentary(config, {})


def test_documentary_cues_follow_mapped_source_ticks_once():
    def state(tick):
        return {"crashed": tick == 3, "jumping": tick == 1}

    def tick(frame):
        return frame // 2

    track = SimpleNamespace(start=0, tick=tick, asset="demo")
    scene = SimpleNamespace(id="intro", frames=8, tracks=[track])
    shot = SimpleNamespace(chapter="opening", scene=scene, start=0)
    media = SimpleNamespace(state=state, last=3, record={"end_reason": "collision"})
    assert list(sound_events([shot], {"demo": media})) == [
        (0, "chapter", "intro", None),
        (2, "jump", "intro", 1),
        (6, "collision", "intro", 3),
    ]


def test_synthesized_pcm_is_stereo_with_exact_sample_count(tmp_path):
    target = tmp_path / "score.wav"
    proof = render_sound(target, 114, [(25, "collision", "sample", 25)])
    with wave.open(str(target), "rb") as pcm:
        assert (pcm.getnchannels(), pcm.getframerate(), pcm.getnframes()) == (2, 48000, 91200)
    assert proof["source_peak_dbfs"] < -1
    assert proof["events"] == {"collision": 1}
