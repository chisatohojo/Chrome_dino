import json
from pathlib import Path
from wave import open as wave_open

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from chrome_dino import CHROMIUM_ENV_VERSION, PIXEL_ENV_ID, cnn_replay
from chrome_dino.cinema import Scene, audio_track, source_path, subtitle_lines, timeline
from chrome_dino.cinema_codec import encode_frames, tool, verify_video
from chrome_dino.cinema_media import Media
from chrome_dino.cinema_visuals import BG, heat_image, mlp_edges, neat_graph
from chrome_dino.cnn import ARCHITECTURE, PixelQNetwork
from chrome_dino.dqn import QNetwork
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import EXPECTED_BUILD, save_json
from chrome_dino.pixel_env import PIXEL_VERSION, STACK, png_frame


def spec(**edit):
    return {
        "id": "sample",
        "title": "Sample",
        "layout": "policy",
        "frames": 6,
        "tracks": [{"asset": "test", "start": 1, "end": 10, "rate": "1/2"}],
        **edit,
    }


def test_integer_mapping_greedy_frame_and_half_speed():
    (scene,) = timeline({"scenes": [spec()]}, {"test": {"verified_ticks": 10}})
    assert [scene.mapping(i)["sources"][0]["tick"] for i in range(6)] == [1, 1, 2, 2, 3, 3]
    assert scene.visual_key(0) == scene.visual_key(1)
    assert scene.mapping(3)["sources"][0]["rate"] == "1/2"


def test_limit_cut_includes_exactly_18000_ticks_and_terminal():
    scene = Scene.load(
        spec(frames=18000, tracks=[{"asset": "test", "start": 1, "end": 18000}]),
        {"test": {"verified_ticks": 18000}},
    )
    assert scene.tracks[0].tick(0) == 1
    assert scene.tracks[0].tick(17999) == 18000
    assert not scene.tracks[0].holding(17999)


def test_timeline_rejects_implicit_hold_and_duplicate_scene():
    assets = {"test": {"verified_ticks": 10}}
    with pytest.raises(ValueError, match="tail_hold"):
        Scene.load(spec(frames=60), assets)
    with pytest.raises(ValueError, match="unique"):
        timeline({"scenes": [spec(), spec()]}, assets)
    pinned = Scene.load(spec(frames=5, tracks=[{"asset": "test", "rate": 0}]), assets)
    assert pinned.mapping(4)["sources"] == [{"asset": "test", "tick": 0, "hold": True, "rate": "0"}]


def test_night_marker_and_particular_fade_frame_use_relative_clock():
    row = spec(
        frames=12,
        fade_frames=3,
        tracks=[{"asset": "test", "start": "night", "lead": 2, "tail_hold": True}],
    )
    scene = Scene.load(row, {"test": {"verified_ticks": 14, "first_night_tick": 11}})
    assert scene.mapping(2)["sources"][0]["tick"] == 11
    assert scene.mapping(2)["fade"] == [3, 3]
    assert scene.mapping(3)["fade"] is None
    assert scene.mapping(11)["sources"][0]["hold"]


@pytest.mark.parametrize("private", ("../secret", "D:/test", "C:drive-relative", r"..\vault"))
def test_public_manifest_rejects_absolute_and_traversing_paths(private):
    with pytest.raises(ValueError):
        source_path(Path("outputs"), private)


def test_subtitles_use_width_bound_for_japanese_and_english():
    message = "日本語の字幕テスト Alpha Beta Gamma"
    lines = subtitle_lines(message, len, 12)
    assert all(0 < len(line) <= 12 for line in lines)
    assert "".join(lines).replace(" ", "") == message.replace(" ", "")


def make_native(tmp_path):
    (tmp_path / "png").mkdir()
    for tick in range(2):
        frame = Image.new("RGB", (600, 150), (247, 247, 247))
        ImageDraw.Draw(frame).rectangle((42 + tick, 38, 62 + tick, 61), fill=(80, 80, 80))
        frame.save(tmp_path / "png" / f"frame_{tick:08d}.png")
    save_json(tmp_path / "initial.json", {"tick": 0})
    with (tmp_path / "native.jsonl").open("w", encoding="utf-8") as file:
        for row in (
            {"record": "header"},
            {
                "record": "step",
                "tick": 1,
                "state": {"tick": 1},
                "input": {"jump": False, "down": False},
            },
        ):
            file.write(json.dumps(row) + "\n")
    return {
        "id": "part",
        "verified_ticks": 1,
        "model_format": "baseline_rule",
        "frames": "png",
        "initial": "initial.json",
        "replay": "native.jsonl",
        "model_path": None,
        "trace": None,
    }


def test_media_aligns_initial_action_and_terminal(tmp_path):
    item = Media(tmp_path, make_native(tmp_path))
    assert item.state(0)["tick"] == 0 and item.state(1)["tick"] == 1
    assert item.action(0) == 0 and item.action(1) is None
    assert item.rgb(1, (600, 150)).size == (600, 150)
    (tmp_path / "model.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="weight digest"):
        Media(tmp_path, {**item.record, "model_path": "model.pt", "model_sha256": "expected"})


def test_mlp_connections_refer_to_real_model_weights():
    model = QNetwork()
    with torch.no_grad():
        model.first.weight.zero_()
        model.first.weight[3, 2] = -9
    edges = mlp_edges({"model_format": "fixed_mlp"}, model, "summary")
    assert (2, 3, -9.0) in edges[0]
    assert [len(layer) for layer in edges] == [14, 14, 14]


def test_neat_draws_retained_ids_new_node_and_disabled_connection():
    old = {
        "inputs": [-1],
        "outputs": [0, 1, 2],
        "nodes": [{"id": i} for i in range(3)],
        "connections": [{"source": -1, "target": 0, "weight": 1, "enabled": True, "innovation": 1}],
    }
    child = {
        **old,
        "nodes": [*old["nodes"], {"id": 4}],
        "connections": [
            {**old["connections"][0], "enabled": False},
            {"source": -1, "target": 4, "weight": -2, "enabled": True, "innovation": 2},
            {"source": 4, "target": 0, "weight": 1, "enabled": True, "innovation": 3},
        ],
    }
    canvas = Image.new("RGB", (720, 405), BG)
    neat_graph(
        ImageDraw.Draw(canvas),
        child,
        {"nodes": {"-1": 1, "4": 0.45}},
        (20, 10, 690, 390),
        compare=old,
    )
    assert len(canvas.getcolors(maxcolors=100_000)) > 15


def test_cnn_stack_and_activation_are_recomputed_from_original_png(tmp_path):
    data = make_native(tmp_path)
    model = PixelQNetwork().eval()
    with torch.no_grad():
        model.output.bias[:] = torch.tensor([20, -20, -20])
    weights = tmp_path / "model.pt"
    torch.save(
        {
            "manifest": {
                "environment": PIXEL_ENV_ID,
                "environment_version": CHROMIUM_ENV_VERSION,
                "architecture": ARCHITECTURE,
                "observation": PIXEL_VERSION,
                "shape": list(STACK),
                "browser": EXPECTED_BUILD,
            },
            "online": model.state_dict(),
        },
        weights,
    )
    gray = png_frame((tmp_path / "png/frame_00000000.png").read_bytes())
    stack = np.stack([gray] * 4)
    proof = cnn_replay.state_measurements(model, stack, 0)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "{}\n" + json.dumps({**proof, "greedy": 0, "decision": {"action": 0}}) + "\n",
        encoding="utf-8",
    )
    media = Media(
        tmp_path,
        {
            **data,
            "model_format": "pixel_cnn",
            "trace": trace.name,
            "model_path": weights.name,
            "model_sha256": digest_file(weights),
        },
    )
    observed, activations = media.cnn(0)
    np.testing.assert_array_equal(observed, stack)
    assert activations is not None and [r.shape for r in activations] == [
        (16, 23, 98),
        (32, 11, 48),
        (32, 5, 23),
        (64,),
        (3,),
    ]
    assert media.cnn(1)[1] is None and heat_image(activations[0][0], 1).size == (98, 23)


def test_audio_mixer_writes_800_stereo_samples_per_video_frame(tmp_path):
    scene = Scene.load(spec(), {"test": {"verified_ticks": 10}})
    destination = tmp_path / "mix.wav"
    audio_track(destination, [scene], tmp_path)
    with wave_open(str(destination), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (
            48_000,
            2,
            4_800,
        )
        assert set(audio.readframes(4800)) == {0}


def test_real_encoder_checks_cfr_av_decode_and_faststart(tmp_path):
    try:
        tool("ffmpeg")
        tool("ffprobe")
    except FileNotFoundError:
        pytest.skip("FFmpeg and FFprobe are needed for the Cinema codec smoke")
    scene = Scene.load(spec(frames=12), {"test": {"verified_ticks": 10}})
    wav = tmp_path / "mix.wav"
    audio_track(wav, [scene], tmp_path)
    out = tmp_path / "clip.mp4"
    frames = (Image.new("RGB", (160, 90), (i * 19, 40, 230 - i * 15)) for i in range(12))
    encode_frames(out, frames, (160, 90), wav, tmp_path / "encoding.log", "libx264")
    proof = verify_video(out, (160, 90), 12, set())
    assert proof["full_decode"] and proof["faststart"]
    assert proof["pts_spacing"] == 1000 and proof["av_end_difference_samples"] == 0
