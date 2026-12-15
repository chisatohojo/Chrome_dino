"""Render the five Cinema prototypes, with reusable audited output receipts."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from phase3_2_train import session
from phase3_train import resource_samples
from phase4_0_train import resources
from phase5_train import configure
from phase7_audit import FREEZE, frozen_source

from chrome_dino.cinema import FORMATS, SAMPLES_PER_FRAME, audio_track, timeline
from chrome_dino.cinema_codec import encode_frames, encode_png, verify_video, versions
from chrome_dino.cinema_media import Media
from chrome_dino.cinema_studio import SIZE, Studio
from chrome_dino.cinema_visuals import Research
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.final_evaluation import fingerprint
from chrome_dino.genetic_training import read

CONFIGS = Path("configs/cinema")
NAMES = ("A-mlp", "B-evolution", "C-cnn", "D-cinema", "E-endurance")


def assets(root):
    manifest = read(root / "manifests/materials.json")
    if manifest["version"] != 1 or manifest["phase6_freeze"] != FREEZE:
        raise ValueError("Cinema materials refer to a different Phase 6 freeze")
    return manifest["assets"]


def studio(root, config, selected=None):
    catalog = assets(root)
    document = read(config)
    scenes = timeline(document, catalog)
    if selected:
        scenes = [item for item in scenes if item.id == selected]
        if len(scenes) != 1:
            raise ValueError("requested scene is not present")
    needed = {t.asset for scene in scenes for t in scene.tracks}
    media = {name: Media(root.parent, catalog[name]) for name in needed}
    research = Research()
    return scenes, media, research, document["title"]


def benchmark(root):
    output = root / "verification/render-benchmark.json"
    if output.exists():
        return read(output)
    out = Path(mkdtemp(prefix="render-benchmark-", dir=root))
    scenes, media, research, name = studio(root, CONFIGS / "E-endurance.json")
    scene = replace(scenes[0], frames=120)
    wav = out / "equal-audio.wav"
    audio_track(wav, [scene], root / "audio")
    view = Studio(scene, media, research, name)
    start = perf_counter()
    encode_frames(
        out / "pipe.mp4",
        (view.render(i) for i in range(scene.frames)),
        SIZE,
        wav,
        out / "pipe.log",
        "h264_nvenc",
    )
    pipe_seconds = perf_counter() - start
    png = out / "frames"
    png.mkdir()
    start = perf_counter()
    for i in range(scene.frames):
        view.render(i).save(png / f"{i:08d}.png", compress_level=1)
    png_seconds = perf_counter() - start
    start = perf_counter()
    encode_png(out / "png.mp4", png, wav, "h264_nvenc")
    encode_seconds = perf_counter() - start
    result = {
        "frames": scene.frames,
        "size": list(SIZE),
        "versions": versions(),
        "encoder": "h264_nvenc",
        "pipe_seconds": pipe_seconds,
        "pipe_intermediate_rgb_bytes_on_disk": 0,
        "png_write_seconds": png_seconds,
        "png_encode_seconds": encode_seconds,
        "png_intermediate_bytes": sum(p.stat().st_size for p in png.glob("*.png")),
        "mode": "rawvideo pipe",
    }
    verify_video(out / "pipe.mp4", SIZE, scene.frames, set())
    verify_video(out / "png.mp4", SIZE, scene.frames, set())
    save_json(output, result)
    print("render benchmark", result, flush=True)
    return result


def scenes_fingerprint(config, scenes, media, size, encoder):
    return fingerprint(
        {
            "timeline": digest_file(config),
            "scene_ids": [scene.id for scene in scenes],
            "model_and_trajectory": {
                asset: [item.record["model_sha256"], item.record["trajectory_sha256"]]
                for asset, item in media.items()
            },
            "size": size,
            "encoder": encoder,
            "versions": versions(),
            "render_sources": {
                path.name: digest_file(path)
                for path in sorted(Path("src/chrome_dino").glob("cinema*.py"))
            },
        }
    )


def render(root, name, selected=None, mode="full", encoder="h264_nvenc"):
    config = CONFIGS / f"{name}.json"
    scenes, media, research, title = studio(root, config, selected)
    size = FORMATS[mode]
    label = (
        name + (f"--{selected}" if selected else "") + ("--preview" if mode == "preview" else "")
    )
    renders = root / ("renders" if mode == "full" else "previews")
    renders.mkdir(exist_ok=True, parents=True)
    verify = root / "verification" / f"{label}.json"
    target = renders / f"{label}.mp4"
    fingerprint_value = scenes_fingerprint(config, scenes, media, size, encoder)
    if verify.exists():
        existing = read(verify)
        if existing["render_input"] != fingerprint_value or existing["sha256"] != digest_file(
            target
        ):
            raise ValueError("cached Cinema output refers to different inputs")
        print("reused", label, flush=True)
        return existing
    if target.exists():
        raise FileExistsError(f"{label} exists without its verification receipt")
    temporary = Path(mkdtemp(prefix=f".{label}-render-", dir=renders))
    wav = temporary / "mix.wav"
    audio_track(wav, scenes, root / "audio")
    mapping = temporary / "timeline.jsonl"
    repeated = set()
    duration = sum(scene.frames for scene in scenes)
    film = temporary / "clip.mp4"
    preview = temporary / "preview.png"

    def output():
        index = 0
        previous = None
        with mapping.open("x", encoding="utf-8", newline="\n") as plan:
            for scene in scenes:
                view = Studio(scene, media, research, title)
                print(label, scene.id, "start", index, flush=True)
                for i in range(scene.frames):
                    key = scene.visual_key(i)
                    if key == previous:
                        repeated.add(index)
                    row = {
                        "frame": index,
                        "audio_start_sample": index * SAMPLES_PER_FRAME,
                        **scene.mapping(i),
                    }
                    plan.write(json.dumps(row, separators=(",", ":")) + "\n")
                    image = view.render(i, size)
                    if index == min(90, duration - 1):
                        image.save(preview)
                    yield image
                    previous = key
                    index += 1
                    if index % 600 == 0:
                        print(label, "frames", index, duration, flush=True)

    started = perf_counter()
    with resource_samples() as memory:
        encode_frames(film, output(), size, wav, temporary / "ffmpeg.log", encoder)
    rendered = perf_counter() - started
    check_start = perf_counter()
    proof = verify_video(film, size, duration, repeated)
    proof.update(
        render_input=fingerprint_value,
        sha256=digest_file(film),
        size_bytes=film.stat().st_size,
        render_seconds=rendered,
        verification_seconds=perf_counter() - check_start,
        resource_samples=len(memory),
        resources=resources(memory),
        source_config=config.as_posix(),
        encoder=encoder,
        ffmpeg_versions=versions(),
        map_sha256=digest_file(mapping),
        scenes=[
            {
                "id": scene.id,
                "frames": scene.frames,
                "sources": [{**asdict(t), "rate": str(t.rate)} for t in scene.tracks],
            }
            for scene in scenes
        ],
    )
    for directory in ("timeline", "audio", "previews"):
        (root / directory).mkdir(exist_ok=True)
    film.rename(target)
    mapping.rename(root / "timeline" / f"{label}.jsonl")
    wav.rename(root / "audio" / f"{label}.wav")
    preview.rename(root / "previews" / f"{label}.png")
    save_json(verify, proof)
    print("verified", label, duration, f"{rendered:.2f}s", flush=True)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("benchmark", "render", "all"))
    parser.add_argument("--movie", choices=NAMES)
    parser.add_argument("--scene")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    args = parser.parse_args()
    configure()
    frozen_source()
    lock = args.root / "renders"
    lock.mkdir(exist_ok=True)
    with session(lock):
        if args.stage in ("benchmark", "all"):
            benchmark(args.root)
        if args.stage != "benchmark":
            movies = (args.movie,) if args.movie else NAMES
            if args.scene and not args.movie:
                raise ValueError("scene extraction requires one named movie")
            for movie in movies:
                render(args.root, movie, args.scene, "preview" if args.preview else "full")


if __name__ == "__main__":
    main()
