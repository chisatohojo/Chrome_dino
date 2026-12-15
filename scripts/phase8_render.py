"""Render and validate the Phase 8 documentary from its editorial timeline."""

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from phase3_2_train import session
from phase3_train import resource_samples
from phase4_0_train import resources
from phase5_train import configure
from phase7_audit import frozen_source
from phase7_render import assets, scenes_fingerprint
from PIL import Image

from chrome_dino.cinema import FORMATS, SAMPLES_PER_FRAME
from chrome_dino.cinema_codec import encode_frames, probe, tool, verify_video, versions
from chrome_dino.cinema_final import DocumentaryStudio, chapter_rows, documentary, subtitles
from chrome_dino.cinema_media import Media
from chrome_dino.cinema_sound import render_sound, sound_events
from chrome_dino.cinema_visuals import Research
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read

CONFIG = Path("configs/cinema/final.json")
MAIN = "chrome-dino-ai-final"
PREVIEW = f"{MAIN}-720p"
ENDURANCE = "chrome-dino-ai-endurance"
ENCODER = "h264_nvenc"


def inputs(root):
    catalog = assets(root)
    shots = documentary(read(CONFIG), catalog)
    labels = {track.asset for shot in shots for track in shot.scene.tracks}
    return shots, {label: Media(root.parent, catalog[label]) for label in sorted(labels)}


def output_paths(root, name):
    folder = "previews" if name == PREVIEW else "renders"
    return root / folder / f"{name}.mp4", root / "verification" / f"{name}.json"


def prepare_sound(root, shots, media, timeline_hash):
    wav = root / "audio/documentary.wav"
    receipt = root / "audio/documentary.json"
    if receipt.exists():
        existing = read(receipt)
        if existing["timeline_sha256"] == timeline_hash and existing["wav_sha256"] == digest_file(
            wav
        ):
            return wav, existing
        raise ValueError("documentary audio source differs from the verified timeline")
    events = list(sound_events(shots, media))
    temporary = Path(mkdtemp(prefix=".audio-", dir=wav.parent)) / "documentary.wav"
    details = render_sound(temporary, shots[-1].stop, events)
    rows = [
        {"frame": f, "sample": f * SAMPLES_PER_FRAME, "sound": k, "shot": shot, "source_tick": t}
        for f, k, shot, t in events
    ]
    save_json(root / "audio/cues.json", rows)
    temporary.rename(wav)
    details.update(timeline_sha256=timeline_hash, wav_sha256=digest_file(wav))
    save_json(receipt, details)
    return wav, details


def artwork(root, shots, media):
    research = Research()
    folder = root / "verification/frames"
    folder.mkdir(exist_ok=True)
    for shot in shots:
        movie = DocumentaryStudio(shot.scene, media_for(shot, media), research, shot.chapter_title)
        review = movie.render(min(shot.scene.frames // 2, 300))
        review.resize((960, 540), Image.Resampling.BILINEAR).save(folder / f"{shot.scene.id}.png")


def media_for(shot, media):
    return {t.asset: media[t.asset] for t in shot.scene.tracks}


def frames(shots, media, size, mapfile, repeated):
    research = Research()
    with mapfile.open("x", encoding="utf-8", newline="\n") as plan:
        for shot in shots:
            scene = shot.scene
            movie = DocumentaryStudio(scene, media_for(shot, media), research, shot.chapter_title)
            last_key = None
            print(scene.id, shot.start, flush=True)
            for i in range(scene.frames):
                frame = shot.start + i
                item = scene.mapping(i)
                key = scene.visual_key(i)
                if last_key == key:
                    repeated.add(frame)
                else:
                    image = movie.render(i)
                    if image.size != size:
                        image = image.resize(size, Image.Resampling.BILINEAR)
                entry = {
                    "frame": frame,
                    "audio_start_sample": frame * SAMPLES_PER_FRAME,
                    "chapter": shot.chapter,
                    "cut": shot.cut and i == 0,
                    **item,
                }
                plan.write(json.dumps(entry, separators=(",", ":")) + "\n")
                yield image
                last_key = key
                if (frame + 1) % 1800 == 0:
                    print("frames", frame + 1, shots[-1].stop, flush=True)


def audio_verification(movie):
    result = subprocess.run(
        [
            tool("ffmpeg"),
            "-nostats",
            "-hide_banner",
            "-xerror",
            "-i",
            str(movie),
            "-vn",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    stats = result.stderr.rsplit("Summary:", 1)[-1]
    fields = (
        ("integrated_lufs", r"\bI:\s+(-?[\d.]+) LUFS"),
        ("range_lu", r"\bLRA:\s+(-?[\d.]+) LU"),
        ("true_peak_dbtp", r"\bPeak:\s+(-?(?:[\d.]+|inf)) dBFS"),
    )
    found = {key: re.search(pattern, stats).group(1) for key, pattern in fields}
    if float(found["true_peak_dbtp"]) > -1:
        raise ValueError("documentary encoded audio exceeds -1 dBTP")
    return {key: value if value == "-inf" else float(value) for key, value in found.items()}


def render(root, name, shots, media):
    size = FORMATS["preview" if name == PREVIEW else "full"]
    target, receipt = output_paths(root, name)
    count = shots[-1].stop
    timeline_hash = digest_file(CONFIG)
    version_hash = hashlib.sha256()
    for path in (Path(__file__), Path("scripts/phase8_assets.py")):
        version_hash.update(path.read_bytes())
    version_hash.update(
        scenes_fingerprint(CONFIG, [s.scene for s in shots], media, size, ENCODER).encode()
    )
    fingerprint = version_hash.hexdigest()
    if receipt.is_file():
        previous = read(receipt)
        if previous["render_input"] != fingerprint or previous["sha256"] != digest_file(target):
            raise ValueError("verified documentary output requires a separate version directory")
        return previous
    if target.exists():
        raise FileExistsError("documentary MP4 exists without a completed receipt")
    temp = Path(mkdtemp(prefix=f".{name}-", dir=target.parent))
    wav, master_audio = prepare_sound(root, shots, media, timeline_hash)
    mp4, mapping = temp / "movie.mp4", temp / "map.jsonl"
    repeat = set()
    begin = perf_counter()
    with resource_samples() as memory:
        encode_frames(
            mp4,
            frames(shots, media, size, mapping, repeat),
            size,
            wav,
            temp / "encode.log",
            ENCODER,
        )
    render_time = perf_counter() - begin
    begin = perf_counter()
    proof = verify_video(mp4, size, count, repeat)
    stream = probe(mp4, "-select_streams", "v:0", "-show_entries", "stream=profile,nb_frames")[
        "streams"
    ][0]
    if stream["profile"] != "High" or int(stream["nb_frames"]) != count:
        raise ValueError("FFprobe did not confirm H.264 High and the full frame count")
    proof.update(
        profile=stream["profile"],
        sha256=digest_file(mp4),
        size_bytes=mp4.stat().st_size,
        audio_levels=audio_verification(mp4),
        source_audio=master_audio,
        render_seconds=render_time,
        verification_seconds=perf_counter() - begin,
        resources=resources(memory),
        encoder=ENCODER,
        ffmpeg=versions(),
        render_input=fingerprint,
        config_sha256=timeline_hash,
        map_sha256=digest_file(mapping),
        ffprobe_frames=int(stream["nb_frames"]),
        chapters=chapter_rows(shots),
        subtitle_sha256=digest_file(root / "subtitles/ja.srt"),
        shots=[
            {
                "frame": s.start,
                "end": s.stop,
                "id": s.scene.id,
                "chapter": s.chapter,
                "cut": s.cut,
                "fade_frames": s.scene.transition,
                "tracks": [{**asdict(t), "rate": str(t.rate)} for t in s.scene.tracks],
            }
            for s in shots
        ],
    )
    mapping.rename(root / "timeline" / f"{name}.jsonl")
    mp4.rename(target)
    save_json(receipt, proof)
    print("Verified", name, count, f"{render_time:.2f}s", flush=True)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frames", "preview", "master"))
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    args = parser.parse_args()
    configure()
    frozen_source()
    root = args.root
    with session(root):
        shots, media = inputs(root)
        atomic_text(root / "subtitles/ja.srt", subtitles(shots))
        save_json(root / "timeline/chapters.json", chapter_rows(shots))
        if args.stage == "frames":
            artwork(root, shots, media)
        elif args.stage == "preview":
            render(root, PREVIEW, shots, media)
        else:
            approval = read(root / "verification/preview-review.json")
            preview, _ = output_paths(root, PREVIEW)
            if approval["sha256"] != digest_file(preview) or approval[
                "config_sha256"
            ] != digest_file(CONFIG):
                raise ValueError("master rendering requires the reviewed preview and edit")
            render(root, MAIN, shots, media)


if __name__ == "__main__":
    main()
