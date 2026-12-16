"""Render the four 1080p60 ghost prototypes with synchronized event audio."""

import argparse
import hashlib
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
from phase3_2_train import session
from phase3_train import resource_samples
from phase4_0_train import resources
from phase5_train import configure
from phase8_1_audit import ROOT
from phase8_1_capture import episode_rows
from phase8_render import audio_verification

from chrome_dino.cinema import FPS, SAMPLES_PER_FRAME
from chrome_dino.cinema_codec import encode_frames, probe, verify_video, versions
from chrome_dino.cinema_media import Media
from chrome_dino.cinema_sound import render_sound
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read
from chrome_dino.ghost_studio import SIZE, TITLE_FRAMES, GhostStudio

CONFIG = Path("configs/cinema/ghost-prototypes.json")
NAMES = ("A-ghost-survival", "B-dqn-checkpoints", "C-generation-runs", "D-opening-90s")
IMPACT_NAMES = (NAMES[0], NAMES[3])


def paths(root, name):
    return root / "renders" / f"{name}.mp4", root / "verification" / f"{name}.json"


def edit(name, impact=False):
    shots = read(CONFIG)[name]
    if (
        sum(shot["seconds"] for shot in shots)
        != dict(zip(NAMES, (44, 42, 44, 90), strict=True))[name]
    ):
        raise ValueError("invalid prototype duration")
    for shot in shots:
        rate = Fraction(shot["rate"])
        if not 0 < rate <= 1:
            raise ValueError("prototype playback must be equal or slower than the native capture")
        shot["speed"] = f"{float(rate):g}×"
        shot["frames"] = shot["seconds"] * FPS
        if impact and shot["group"] != "exploration":
            shot["impact"] = True
    return shots


def source_tick(shot, frame):
    rate = Fraction(shot["rate"])
    return shot["start"] + frame * rate.numerator // rate.denominator


@lru_cache(maxsize=4)
def genome_graphs(path):
    return torch.load(path, map_location="cpu", weights_only=False)["neat_population"]["genomes"]


class Sources:
    def __init__(self, root, shots):
        self.root = root
        self.proof = read(root / "manifests/ghosts.json")
        self.camera_path = root / self.proof["camera"]["frame_directory"]
        self.groups = self.proof["groups"]
        self.actors = {}
        needed = {i for shot in shots for i in self.groups.get(shot["group"], ())}
        needed.add(self.proof["camera"]["id"])
        for name in sorted(needed):
            record = self.proof["people"][name]
            path = root / record["record"]
            if digest_file(path) != record["record_sha256"]:
                raise ValueError(f"prototype actor evidence differs: {name}")
            self.actors[name] = (record, episode_rows(path))
        self.camera = self.actors[self.proof["camera"]["id"]][1]
        self.single = None
        if any(shot["group"] == "exploration" for shot in shots):
            asset = read(root.parent / "phase7/manifests/materials.json")["assets"]["hddqn-hold"]
            self.single = Media(root.parent, asset)
        self.graphs = {}
        for key, old in (("neat43-1209", None), ("neat44-1242", "neat43-1209")):
            if key in self.actors:
                person = self.actors[key][0]
                path = root.parent / person["model_file"]
                if digest_file(path) != person["model_sha256"]:
                    raise ValueError("NEAT graph source checkpoint differs")
                graph = genome_graphs(path)[person["person"]["id"]]["graph"]
                self.graphs[key] = (graph, self.graphs[old][0] if old in self.graphs else None)

    def view(self, shot):
        group = shot["group"]
        members = {name: self.actors[name] for name in self.groups.get(group, ())}
        single = self.single if group == "exploration" else None
        maximum = single.last if single else self.proof["camera"]["ticks"]
        if source_tick(shot, shot["frames"] - 1) > maximum:
            raise ValueError(f"shot exceeds native footage: {shot['id']}")
        return GhostStudio(
            shot,
            self.camera_path,
            self.camera,
            members,
            self.root / "assets/sprites",
            single,
            self.graphs,
        )


def events(shots, sources):
    events = []
    offset = 0
    for shot in shots:
        view = sources.view(shot)
        events.append((offset, "chapter", shot["id"], source_tick(shot, 0)))
        last_sound = -100
        previous = -1
        for i in range(shot["frames"]):
            tick = source_tick(shot, i)
            if tick == previous:
                continue
            if view.single:
                if (
                    tick
                    and view.single.state(tick)["jumping"]
                    and not view.single.state(tick - 1)["jumping"]
                ):
                    events.append((offset + i, "jump", shot["id"], tick))
            elif view.impacts:
                if tick in view.collisions and i - last_sound >= 8:
                    events.append((offset + i, "dropout", shot["id"], tick))
                    last_sound = i
            elif i - last_sound >= 7 and any(
                end == tick and crash for end, crash in zip(view.ends, view.collided, strict=True)
            ):
                events.append((offset + i, "collision", shot["id"], tick))
                last_sound = i
            previous = tick
        offset += shot["frames"]
    return events


def plan_line(view, shot, frame, tick, offset):
    row = {
        "frame": offset + frame,
        "sample": (offset + frame) * SAMPLES_PER_FRAME,
        "shot": shot["id"],
        "tick": tick,
        "rate": shot["rate"],
        "cut": bool(shot.get("cut") and frame == 0),
        "transition": 18 if shot.get("cut") else 0,
    }
    if view.single:
        row.update(asset="hddqn-hold", action=view.single.action(tick))
        return row
    alive = view.alive(tick)
    focused = view.focus(tick, alive)
    drawn = []
    for i, record in enumerate(view.cohort):
        p = view.pose(i, tick, focused)
        if p:
            drawn.append([record["id"], p.frame["state"]["tick"], p.opacity, p.frame["poses"]])
    row.update(
        course="OPEN-01",
        alive=sum(alive),
        out=len(alive) - sum(alive),
        focus=view.ids[focused] if focused is not None else None,
        poses=drawn,
    )
    event = view.recent_impact(tick) if view.impacts else None
    if event:
        row["impact"] = {
            "tick": event.tick,
            "count": event.count,
            "markers": [list(p) for p in event.markers],
        }
    return row


def draw_all(name, shots, sources, mapping, still, repeated):
    offset = 0
    with mapping.open("x", encoding="utf-8", newline="\n") as stream:
        for shot in shots:
            view = sources.view(shot)
            previous = -1
            for i in range(shot["frames"]):
                tick = source_tick(shot, i)
                row = plan_line(view, shot, i, tick, offset)
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                animating = i < 18 or bool(shot.get("over_game") and i < TITLE_FRAMES)
                if tick != previous or animating:
                    image = view.render(i, tick)
                if tick == previous:
                    repeated.add(offset + i)
                if offset + i == 350:
                    image.save(still)
                yield image
                previous = tick
            offset += shot["frames"]
            print(name, shot["id"], offset, flush=True)


def render(root, name, *, impact=False):
    output = root / "impact-review" if impact else root
    target, receipt = paths(output, name)
    if impact:
        for folder in ("renders", "verification", "audio", "timeline", "previews"):
            (output / folder).mkdir(parents=True, exist_ok=True)
    sources_inputs = [
        CONFIG,
        root / "manifests/ghosts.json",
        Path(__file__),
        Path("src/chrome_dino/ghost.py"),
        Path("src/chrome_dino/ghost_studio.py"),
        Path("src/chrome_dino/cinema_sound.py"),
    ]
    checksum = hashlib.sha256(
        "\n".join([str(impact), *(digest_file(p) for p in sources_inputs)]).encode()
    ).hexdigest()
    if receipt.is_file():
        proof = read(receipt)
        if proof["render_input"] != checksum or proof["sha256"] != digest_file(target):
            raise ValueError(f"the verified prototype differs: {name}")
        return
    shots = edit(name, impact=impact)
    sources = Sources(root, shots)
    count = sum(shot["frames"] for shot in shots)
    work = Path(mkdtemp(prefix=f".{name}-", dir=target.parent))
    clip, wav, mapping, still = (
        work / f for f in ("clip.mp4", "audio.wav", "map.jsonl", "still.png")
    )
    sounds = events(shots, sources)
    audio = render_sound(wav, count, sounds)
    repeated = set()
    started = perf_counter()
    with resource_samples() as memory:
        encode_frames(
            clip,
            draw_all(name, shots, sources, mapping, still, repeated),
            SIZE,
            wav,
            work / "ffmpeg.log",
            "h264_nvenc",
        )
    rendered = perf_counter() - started
    check = perf_counter()
    proof = verify_video(clip, SIZE, count, repeated)
    info = probe(clip, "-select_streams", "v:0", "-show_entries", "stream=profile,nb_frames")[
        "streams"
    ][0]
    if info["profile"] != "High" or int(info["nb_frames"]) != count:
        raise ValueError("prototype profile or frame count differs")
    proof.update(
        profile=info["profile"],
        render_input=checksum,
        sha256=digest_file(clip),
        size_bytes=clip.stat().st_size,
        map_sha256=digest_file(mapping),
        audio_levels=audio_verification(clip),
        audio_source=audio,
        render_seconds=rendered,
        verification_seconds=perf_counter() - check,
        resources=resources(memory),
        ffmpeg=versions(),
        shots=shots,
    )
    clip.rename(target)
    wav.rename(output / "audio" / f"{name}.wav")
    still.rename(output / "previews" / f"{name}.png")
    mapping.rename(output / "timeline" / f"{name}.jsonl")
    save_json(
        output / "audio" / f"{name}-cues.json",
        [
            {
                "frame": frame,
                "sample": frame * SAMPLES_PER_FRAME,
                "type": kind,
                "shot": shot,
                "tick": tick,
            }
            for frame, kind, shot, tick in sounds
        ],
    )
    save_json(receipt, proof)
    print("Verified", name, count, f"{rendered:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--movie", choices=NAMES)
    parser.add_argument(
        "--impact", action="store_true", help="render the A/D impact review separately"
    )
    args = parser.parse_args()
    names = IMPACT_NAMES if args.impact else NAMES
    if args.movie and args.movie not in names:
        parser.error("the impact review is limited to prototypes A and D")
    configure()
    with session(args.root):
        for name in (args.movie,) if args.movie else names:
            render(args.root, name, impact=args.impact)
