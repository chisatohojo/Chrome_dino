"""Render the motion-first CINEMA recut and verify every encoded frame."""

import argparse
import gzip
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import torch
from phase7_render import assets
from phase8_1_render import CONFIG as PROTOTYPES
from phase8_1_render import Sources, plan_line, source_tick
from phase8_2_audit import ROOT
from phase8_render import ENCODER, audio_verification
from PIL import Image, ImageDraw

from chrome_dino.cinema import FORMATS, FPS, SAMPLES_PER_FRAME, Scene, subtitle_lines
from chrome_dino.cinema_codec import encode_frames, output_options, probe, tool, verify_video
from chrome_dino.cinema_final import Shot, chapter_rows
from chrome_dino.cinema_media import Media
from chrome_dino.cinema_recut import RecutStudio
from chrome_dino.cinema_sound import render_sound, sound_events
from chrome_dino.cinema_visuals import TEAL, Research, face
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read
from chrome_dino.ghost_studio import TITLE_FRAMES

CONFIG = Path("configs/cinema/final-recut.json")
MAIN = "chrome-dino-ai-recut"
PREVIEW = f"{MAIN}-720p"
BORDER_FRAMES = 18


def compile_edit(document, prototypes, catalog):
    templates = {shot["id"]: shot for cuts in prototypes.values() for shot in cuts}
    shots, ghosts = [], {}
    previous = None
    ids = set()
    start = 0
    for chapter in document["chapters"]:
        for raw in chapter["shots"]:
            spec = {**templates[raw["from"]], **raw} if "from" in raw else raw
            seconds, name = spec["seconds"], spec["id"]
            if type(seconds) is not int or seconds < 3 or name in ids or not spec["subtitle"]:
                raise ValueError(f"invalid editorial shot: {name}")
            ids.add(name)
            if (
                len(spec["subtitle"]) / seconds > 12
                or len(subtitle_lines(spec["subtitle"], face(29).getlength, 1740)) > 2
            ):
                raise ValueError(f"subtitle is too long to read: {name}")
            frames = seconds * FPS
            if "group" in spec:
                group = spec["group"]
                rate = Fraction(spec["rate"])
                if not 0 < rate <= 1 or (group != "exploration" and rate != 1):
                    raise ValueError("cohort collisions must play at native speed")
                cut = previous is not None and previous != (group, spec["start"])
                ghosts[name] = {
                    **spec,
                    "frames": frames,
                    "cut": cut,
                    "speed": f"{float(rate):g}×",
                    "impact": group != "exploration",
                }
                scene = Scene.load({**spec, "frames": frames, "layout": "research"}, catalog)
                previous = (group, source_tick(ghosts[name], frames))
            else:
                cut = previous is not None
                layout = "policy" if spec["layout"] == "stats" else spec["layout"]
                scene = Scene.load({**spec, "frames": frames, "layout": layout}, catalog)
                if not scene.tracks or any(not 0 < track.rate <= 1 for track in scene.tracks):
                    raise ValueError("every native shot needs moving game footage")
                previous = (name, None)
            shots.append(Shot(scene, chapter["id"], chapter["title"], start, cut))
            start += frames
    if not 8 * 60 * FPS <= start <= 12 * 60 * FPS:
        raise ValueError("recut must be eight to twelve minutes long")
    return shots, ghosts


class Production:
    def __init__(self, root):
        self.root = root
        catalog = assets(root.parent / "phase8")
        self.shots, self.ghosts = compile_edit(read(CONFIG), read(PROTOTYPES), catalog)
        self.media = {
            k: Media(root.parent, catalog[k])
            for k in sorted({t.asset for s in self.shots for t in s.scene.tracks})
        }
        inventory = [
            {**shot, "group": "A" if shot["group"] == "updates" else shot["group"]}
            for shot in self.ghosts.values()
        ]
        self.sources = Sources(root.parent / "phase8-1", inventory)
        self.sources.groups["updates"] = [
            key
            for key in self.sources.groups["A"]
            if key.startswith(("HDDQN-", "PER-")) or key == "DQN-C-0300000"
        ]
        self.research = Research()
        self.chapters = chapter_rows(self.shots)
        self.count = self.shots[-1].stop

    def view(self, shot):
        scene = shot.scene
        if scene.id in self.ghosts:
            return self.sources.view(self.ghosts[scene.id])
        return RecutStudio(
            scene,
            {t.asset: self.media[t.asset] for t in scene.tracks},
            self.research,
            shot.chapter_title,
        )

    def sound(self):
        events = [e for e in sound_events(self.shots, self.media) if e[1] != "chapter"]
        last_drop = -100
        for shot in self.shots:
            spec = self.ghosts.get(shot.scene.id)
            if not spec:
                continue
            view = self.view(shot)
            previous = -1
            for i in range(shot.scene.frames):
                tick = source_tick(spec, i)
                if tick == previous:
                    continue
                frame = shot.start + i
                if tick in view.collisions and frame - last_drop >= 8:
                    events.append((frame, "dropout", shot.scene.id, tick))
                    last_drop = frame
                elif (
                    view.single
                    and tick
                    and view.single.state(tick)["jumping"]
                    and not (view.single.state(tick - 1)["jumping"])
                ):
                    events.append((frame, "jump", shot.scene.id, tick))
                previous = tick
        return sorted(events)

    def write_audio(self):
        wav = self.root / "audio/recut.wav"
        events = self.sound()
        details = render_sound(wav, self.count, events)
        rows = [
            {"frame": f, "sample": f * SAMPLES_PER_FRAME, "sound": k, "shot": s, "source_tick": t}
            for f, k, s, t in events
        ]
        save_json(self.root / "audio/cues.json", rows)
        save_json(self.root / "audio/recut.json", {**details, "sha256": digest_file(wav)})
        return wav

    def native_line(self, shot, i):
        frame = shot.start + i
        mapped = shot.scene.mapping(i)
        for source in mapped["sources"]:
            media = self.media[source["asset"]]
            tick = source["tick"]
            state = media.state(tick)
            source.update(
                action=media.action(tick),
                score=state["score"],
                night=state["night"],
                crashed=state["crashed"],
                nn=media.network(tick) is not None,
            )
        return {
            "frame": frame,
            "sample": frame * SAMPLES_PER_FRAME,
            "shot": shot.scene.id,
            "cut": shot.cut and i == 0,
            "transition": BORDER_FRAMES if shot.cut else 0,
            **mapped,
        }

    def frames(self, mapping, repeated):
        with gzip.open(mapping, "xt", encoding="utf-8", newline="\n") as stream:
            for shot in self.shots:
                print(shot.scene.id, shot.start, self.count, flush=True)
                view = self.view(shot)
                spec = self.ghosts.get(shot.scene.id)
                previous = None
                visual = None
                for i in range(shot.scene.frames):
                    if spec:
                        tick = source_tick(spec, i)
                        row = plan_line(view, spec, i, tick, shot.start)
                        if view.single:
                            row["nn"] = view.single.network(tick) is not None
                        elif row["focus"] is not None:
                            focused = view.actors[row["focus"]][1][tick]
                            if focused["state"]["tick"] != tick:
                                raise ValueError("focused ghost trace is not synchronized")
                            row.update(action=focused["action"], nn=focused["nn"] is not None)
                        key = (tick,)
                        overlay = i < (TITLE_FRAMES if spec.get("over_game") else 0)
                    else:
                        row = self.native_line(shot, i)
                        key = tuple(s["tick"] for s in row["sources"])
                        overlay = False
                    changing = overlay or (shot.cut and i < BORDER_FRAMES)
                    look = (key, i if changing else None)
                    if key == previous:
                        repeated.add(row["frame"])
                    if look != visual:
                        image = view.render(i, tick) if spec else native_frame(view, shot, i)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    previous, visual = key, look
                    yield image


def native_frame(view, shot, index):
    image = view.render(index)
    if shot.cut and index < BORDER_FRAMES:
        draw = ImageDraw.Draw(image)
        right = 1856 if shot.scene.graph or shot.scene.layout == "split" else 1168
        draw.rectangle(
            (63, 172, right, 662 if shot.scene.graph else 504),
            outline=TEAL,
            width=max(1, 6 - index // 3),
        )
    return image


def preview(main, destination):
    options = output_options(ENCODER)
    options[options.index("1:a:0")] = "0:a:0"
    options[options.index("-vf") + 1] = (
        "scale=1280:720:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p"
    )
    audio = options.index("-c:a")
    options[audio : options.index("-movflags")] = ["-c:a", "copy"]
    subprocess.run(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(main),
            *options,
            str(destination),
        ],
        check=True,
    )


def verify_encode(root, movie, format_name, count, repeated, chapters):
    receipt = verify_video(movie, FORMATS[format_name], count, repeated)
    high = probe(movie, "-select_streams", "v:0", "-show_streams")["streams"][0]["profile"]
    if high != "High":
        raise ValueError("video does not use H.264 High profile")
    receipt.update(
        sha256=digest_file(movie),
        chapters=chapters,
        profile=high,
        audio_levels=audio_verification(movie),
    )
    save_json(root / "verification" / f"{movie.stem}.json", receipt)


def render(production):
    root = production.root
    main = root / "renders" / f"{MAIN}.mp4"
    mapping = root / "timeline/frame-map.jsonl.gz"
    plan = root / "timeline/intentional-repeats.json"
    if not main.exists():
        partial = main.with_name(f".{MAIN}.mp4")
        if partial.exists():
            raise FileExistsError(partial)
        clock = perf_counter()
        wav = production.write_audio()
        repeated = set()
        encode_frames(
            partial,
            production.frames(mapping, repeated),
            FORMATS["full"],
            wav,
            root / "verification/encode.log",
            ENCODER,
        )
        save_json(plan, sorted(repeated))
        partial.rename(main)
        print("Encoded full cut in", round(perf_counter() - clock, 2), "seconds", flush=True)
    repeated = set(read(plan))
    if not (root / "verification" / f"{MAIN}.json").exists():
        verify_encode(root, main, "full", production.count, repeated, production.chapters)
        print("Full decode passed", flush=True)
    low = root / "previews" / f"{PREVIEW}.mp4"
    if not low.exists():
        pending = low.with_name(f".{PREVIEW}.mp4")
        preview(main, pending)
        pending.rename(low)
    if not (root / "verification" / f"{PREVIEW}.json").exists():
        verify_encode(root, low, "preview", production.count, repeated, production.chapters)
        print("Preview decode passed", flush=True)


def artwork(production):
    dest = production.root / "verification/layout"
    dest.mkdir(exist_ok=True)
    for shot in production.shots:
        view = production.view(shot)
        spec = production.ghosts.get(shot.scene.id)
        i = min(285, shot.scene.frames - 1)
        if spec:
            image = view.render(i, source_tick(spec, i))
        else:
            image = native_frame(view, shot, i)
        image.resize((960, 540), Image.Resampling.BILINEAR).save(dest / f"{shot.scene.id}.png")
        print("Layout checked", shot.scene.id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layout", "render"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    production = Production(args.root)
    print("Timeline:", production.count, "frames", flush=True)
    (artwork if args.stage == "layout" else render)(production)
