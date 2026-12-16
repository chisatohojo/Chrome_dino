"""Independently check the recut timeline, sound and Windows playback."""

import argparse
import ctypes
import gzip
import itertools
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from wave import open as wave_open

import numpy as np
import torch
from phase7_playback import player
from phase8_2_audit import ROOT
from phase8_2_render import CONFIG, MAIN, PREVIEW, Production, source_tick
from phase8_finish import audio_boundaries

from chrome_dino.cinema import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME
from chrome_dino.cinema_codec import probe, tool
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read
from chrome_dino.ghost import IMPACT_FADE_TICKS, require_matched


def verified_movie(root, name):
    directory = "previews" if name == PREVIEW else "renders"
    path = root / directory / f"{name}.mp4"
    receipt = read(root / "verification" / f"{name}.json")
    if receipt["sha256"] != digest_file(path):
        raise ValueError(f"encoded movie changed after full decode: {name}")
    return path, receipt


def course_sources(production):
    camera = production.sources.camera
    report = {}
    for name, (record, rows) in production.sources.actors.items():
        end = rows[-1]["state"]
        last = require_matched(camera, rows)
        folder = production.root.parent
        if (
            record["course"] != "OPEN-01"
            or last != record["common_through_tick"]
            or record["score"] != end["score"]
            or record["ticks"] != end["tick"]
            or (record["reason"] == "collision") != end["crashed"]
            or digest_file(folder / record["model_file"]) != record["model_sha256"]
        ):
            raise ValueError(f"cohort archive no longer matches its source: {name}")
        for row in rows:
            if row["nn"] and row["action"] != int(np.argmax(row["nn"]["scores"])):
                raise ValueError(f"recorded ghost action differs from its network: {name}")
        report[name] = {
            "model": record["model"],
            "training_transitions": record["step"],
            "generation": record.get("generation"),
            "individual": record.get("person", {}).get("id"),
            "record_sha256": record["record_sha256"],
            "model_sha256": record["model_sha256"],
            "course_match_0_through_tick": last,
            "terminal_tick": end["tick"],
            "terminal_geometry_checked": end["crashed"],
            "end_reason": record["reason"],
        }
    return report


def verify_ghost(production, view, spec, row, offset, counts, drops):
    tick = source_tick(spec, offset)
    if row["tick"] != tick:
        raise ValueError("ghost footage moved off its native integer clock")
    if view.single:
        if row["action"] != view.single.action(tick):
            raise ValueError("exploration footage differs from its executed input")
        counts["exploration_frames"] += 1
        return
    counts["ghost_frames"] += 1
    actors = view.actors
    live = {
        name
        for name, (record, _) in actors.items()
        if tick < record["ticks"] or (tick == record["ticks"] and record["reason"] != "collision")
    }
    if row["alive"] != len(live) or row["out"] != len(actors) - len(live):
        raise ValueError("ghost counter includes a dead individual")
    visible = {}
    for name, (record, rows) in actors.items():
        end = record["ticks"]
        if name in live:
            visible[name] = (tick, rows[tick])
        elif record["reason"] == "collision" and 0 <= tick - end < IMPACT_FADE_TICKS:
            visible[name] = (end, rows[end])
    if set(visible) != {item[0] for item in row["poses"]}:
        raise ValueError("ghost fade or living membership differs from native ticks")
    for name, drawn_tick, opacity, poses in row["poses"]:
        expected_tick, expected_pose = visible[name]
        if drawn_tick != expected_tick or poses != expected_pose["poses"] or not 0 < opacity <= 1:
            raise ValueError("rendered ghost poses differ from their Chrome states")
    if row["focus"] is not None:
        focus = row["focus"]
        if focus not in live or row["action"] != visible[focus][1]["action"]:
            raise ValueError("focused network shows an action for the wrong ghost")
    if row.get("nn"):
        counts["ghost_nn_frames"] += 1
    if tick in view.collisions:
        item = row["impact"]
        dead = sum(
            record["reason"] == "collision" and tick == record["ticks"]
            for record, _ in actors.values()
        )
        if item["tick"] != tick or item["count"] != dead or len(item["markers"]) > dead:
            raise ValueError("collision cues are inconsistent with the simultaneous group")
        drops.append(
            {
                "shot": row["shot"],
                "frame": row["frame"],
                "tick": tick,
                "count": dead,
                "markers": len(item["markers"]),
                "survivors": len(live),
            }
        )
    if row["course"] != production.sources.proof["course"]:
        raise ValueError("ghost frame used an unverified background")


def timeline(production):
    root = production.root
    mapping = root / "timeline/frame-map.jsonl.gz"
    counts, drops, used = Counter(), [], {}
    with gzip.open(mapping, "rt", encoding="utf-8") as rows:
        for shot in production.shots:
            spec = production.ghosts.get(shot.scene.id)
            view = production.view(shot) if spec else None
            first, last = None, None
            for i in range(shot.scene.frames):
                row = json.loads(next(rows))
                frame = shot.start + i
                if (row["frame"], row["sample"], row["shot"], row["cut"]) != (
                    frame,
                    frame * SAMPLES_PER_FRAME,
                    shot.scene.id,
                    shot.cut and i == 0,
                ):
                    raise ValueError("integer edit clock or audio sample index is discontinuous")
                if spec:
                    verify_ghost(production, view, spec, row, i, counts, drops)
                else:
                    if row != production.native_line(shot, i):
                        raise ValueError("native footage differs from its replay and NN trace")
                    counts["native_nn_frame_sources"] += sum(r["nn"] for r in row["sources"])
                    counts["native_cnn_frame_sources"] += sum(
                        production.media[r["asset"]].kind == "pixel_cnn" for r in row["sources"]
                    )
                    counts["native_frames"] += 1
                first = row if first is None else first
                last = row
            used[shot.scene.id] = {
                "start_frame": shot.start,
                "end_frame": shot.stop,
                "transition_frames": last["transition"],
                "first": first.get("sources", first.get("tick")),
                "last": last.get("sources", last.get("tick")),
                "group": spec["group"] if spec else None,
            }
        if next(rows, None) is not None:
            raise ValueError("frame map contains rows beyond the MP4")
    first = drops[0]
    if (first["tick"], first["count"], first["markers"], first["survivors"]) != (270, 6, 1, 18):
        raise ValueError("opening no longer matches the approved six-ghost collision")
    finish = used["f001-finish"]["last"][0]
    if (finish["tick"], finish["score"], finish["crashed"], finish["action"]) != (
        18000,
        5238,
        False,
        None,
    ):
        raise ValueError("endurance frame does not show the official evaluation boundary")
    if sum(counts[k] for k in ("native_frames", "ghost_frames", "exploration_frames")) != (
        production.count
    ):
        raise ValueError("the verification did not cover every frame")
    cues = read(root / "audio/cues.json")
    drops_by_frame = {r["frame"]: r for r in drops}
    dropout_cues = [c for c in cues if c["sound"] == "dropout"]
    if (
        any(
            c["frame"] not in drops_by_frame
            or c["source_tick"] != drops_by_frame[c["frame"]]["tick"]
            for c in dropout_cues
        )
        or any(b["frame"] - a["frame"] < 8 for a, b in itertools.pairwise(dropout_cues))
        or any(c["sample"] != c["frame"] * SAMPLES_PER_FRAME for c in cues)
        or sum(c["sound"] == "limit" and c["source_tick"] == 18000 for c in cues) != 1
    ):
        raise ValueError("event audio is not aligned with the source event frames")
    return {
        **counts,
        "shots": used,
        "collision_ticks": drops,
        "first_dropout": first,
        "transition_frames": 18,
        "impact_fade_ticks": IMPACT_FADE_TICKS,
        "map_sha256": digest_file(mapping),
        "config_sha256": digest_file(CONFIG),
    }


def audio_sync(root, movie, count):
    original = root / "audio/recut.wav"
    cues = read(root / "audio/cues.json")
    offsets = [c for c in cues if c["sound"] == "limit"]
    for sound in ("jump", "dropout", "collision"):
        group = [c for c in cues if c["sound"] == sound]
        offsets.extend(group[i] for i in sorted({0, len(group) // 2, len(group) - 1}))
    packets = probe(
        movie, "-select_streams", "a:0", "-show_packets", "-show_entries", "packet=pts,dts,duration"
    )["packets"]
    if any(
        a["pts"] + a["duration"] != b["pts"] or a["pts"] != a["dts"]
        for a, b in itertools.pairwise(packets)
    ):
        raise ValueError("AAC packet clock has a gap")
    decoded = subprocess.check_output(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(movie),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    pcm = np.frombuffer(decoded, dtype="<i2").reshape(-1, 2)
    total = count * SAMPLES_PER_FRAME
    if not total <= len(pcm) < total + 1024:
        raise ValueError("AAC decoded length differs beyond legal tail padding")
    measurements = []
    with wave_open(str(original), "rb") as wav:
        if wav.getnframes() != total or wav.getframerate() != SAMPLE_RATE:
            raise ValueError("source PCM is outside the integer sample clock")
        for cue in offsets:
            start = cue["sample"] + 160
            wav.setpos(start)
            width, margin = 4096, 240
            reference = np.frombuffer(wav.readframes(width), dtype="<i2")[1::2].astype(float)
            region = pcm[start - margin : start + width + margin, 1].astype(float)
            shift = int(np.argmax(np.correlate(region, reference, "valid"))) - margin
            comparison = pcm[start + shift : start + shift + width, 1]
            correlation = float(np.corrcoef(comparison, reference)[0, 1])
            if abs(shift) > 24 or correlation < 0.95:
                raise ValueError(f"encoded audio cue differs from source timing: {cue['frame']}")
            measurements.append({**cue, "lag_samples": shift, "correlation": round(correlation, 5)})
    return {
        "aac_packets": len(packets),
        "aac_priming_samples": -packets[0]["pts"],
        "aac_decoder_tail_padding_samples": len(pcm) - total,
        "compared_cues": measurements,
    }


def measurements(root):
    main, proof = verified_movie(root, MAIN)
    _, low = verified_movie(root, PREVIEW)
    production = Production(root)
    if proof["chapters"] != production.chapters or low["chapters"] != production.chapters:
        raise ValueError("encoded receipts have mismatched editorial cuts")
    result = timeline(production)
    result["models"] = course_sources(production)
    result["audio_sync"] = audio_sync(root, main, production.count)
    result["audio_sync"]["chapter_boundaries"] = audio_boundaries(main, proof)
    result["audio_cues_sha256"] = digest_file(root / "audio/cues.json")
    save_json(root / "verification/edit.json", result)
    print("Source, collision, audio and NN clocks verified", flush=True)


def playback(root):
    movie, proof = verified_movie(root, MAIN)
    windows_result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-STA",
            "-Command",
            (
                "$probe=[ScriptBlock]::Create((Get-Content scripts/phase7_media_player.ps1 -Raw "
                "-Encoding UTF8)); & $probe -Video $env:CHROME_DINO_WPF_VIDEO -WpfOnly"
            ),
        ],
        env={**os.environ, "CHROME_DINO_WPF_VIDEO": str(movie.resolve())},
        capture_output=True,
        timeout=30,
        check=True,
    )
    wpf = json.loads(windows_result.stdout)
    if not wpf["validated"] or wpf["engine"] != "Windows WPF MediaPlayer":
        raise ValueError(f"WPF playback verification failed: {wpf}")
    save_json(root / "verification/wpf.json", {"sha256": proof["sha256"], **wpf})
    positions = [s["frame"] / FPS + 0.25 for s in proof["chapters"]]
    positions += [proof["duration_s"] / 2, proof["duration_s"] - 0.5]
    execution_state = ctypes.windll.kernel32.SetThreadExecutionState
    keep_awake = 0x80000000 | 0x00000001 | 0x00000002
    execution_state.argtypes = [ctypes.c_uint]
    execution_state.restype = ctypes.c_uint
    requested = bool(execution_state(keep_awake))
    try:
        result = player(
            root, MAIN, proof, endurance=True, seek_times=positions, foreground_media=True
        )
    finally:
        if requested:
            execution_state(0x80000000)
    result.update(sha256=proof["sha256"], wpf=wpf, windows_keep_awake=requested)
    save_json(root / "verification/playback.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "playback"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (measurements if args.stage == "measure" else playback)(args.root)
