"""Integer-frame CINEMA timeline and PCM track preparation."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import ClassVar
from wave import open as wave_open

import numpy as np

FPS = 60
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = 800
FORMATS = {"full": (1920, 1080), "preview": (1280, 720)}
AUDIO_LAYERS = ("game", "effects", "music", "narration")


def source_path(base, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ":" in relative:
        raise ValueError("CINEMA manifest paths must be relative")
    path = base / relative
    if ".." in Path(relative).parts:
        raise ValueError("CINEMA manifest path traverses out of its base")
    return path


@dataclass(frozen=True)
class Track:
    asset: str
    start: int
    end: int
    rate: Fraction
    tail_hold: bool = False

    def tick(self, frame):
        return min(self.end, self.start + frame * self.rate.numerator // self.rate.denominator)

    def holding(self, frame):
        return self.rate == 0 or frame * self.rate > self.end - self.start

    @classmethod
    def load(cls, spec, assets):
        asset = spec["asset"]
        maximum = assets[asset]["verified_ticks"]
        start = spec.get("start", 0)
        end = spec.get("end", maximum)
        if start == "night":
            start = assets[asset]["first_night_tick"] - spec.get("lead", 90)
        if start == "finish":
            start = max(0, maximum - spec.get("lead", 1200))
        settings = spec.get("rate", "1")
        if isinstance(settings, float):
            raise TypeError("use an integer or exact fraction string for playback rate")
        rate = Fraction(settings)
        if not (
            type(start) is int
            and type(end) is int
            and 0 <= start <= end <= maximum
            and 0 <= rate <= 64
        ):
            raise ValueError(f"invalid playback range: {asset}")
        return cls(asset, start, end, rate, bool(spec.get("tail_hold", False)))


@dataclass(frozen=True)
class Scene:
    id: str
    title: str
    subtitle: str
    layout: str
    frames: int
    tracks: tuple[Track, ...]
    graph: str | None
    transition: int
    audio: dict
    network: str

    layouts: ClassVar[set[str]] = {"title", "policy", "split", "research", "ga", "neat", "cnn"}

    @classmethod
    def load(cls, data, assets):
        length = data["frames"]
        layout = data["layout"]
        transition = data.get("fade_frames", 0)
        tracks = tuple(Track.load(row, assets) for row in data.get("tracks", []))
        if (
            type(length) is not int
            or length < 1
            or not 0 <= transition < length
            or layout not in cls.layouts
        ):
            raise ValueError("invalid scene duration, transition or layout")
        required = 0 if layout in ("title", "research") else 2 if layout == "split" else 1
        if len(tracks) != required:
            raise ValueError("scene layout does not match its tracks")
        if any(
            track.holding(length - 1) and track.rate and not track.tail_hold for track in tracks
        ):
            raise ValueError("scene needs an explicit tail_hold for source exhaustion")
        audio = data.get("audio", {})
        if set(audio) - set(AUDIO_LAYERS):
            raise ValueError("unknown audio track")
        network = data.get("network", "summary")
        if network not in ("summary", "all"):
            raise ValueError("unknown network layout")
        return cls(
            data["id"],
            data["title"],
            data.get("subtitle", ""),
            layout,
            length,
            tracks,
            data.get("graph"),
            transition,
            audio,
            network,
        )

    def mapping(self, frame):
        return {
            "scene": self.id,
            "scene_frame": frame,
            "sources": [
                {
                    "asset": t.asset,
                    "tick": t.tick(frame),
                    "hold": t.holding(frame),
                    "rate": str(t.rate),
                }
                for t in self.tracks
            ],
            "fade": [frame + 1, self.transition] if frame < self.transition else None,
        }

    def visual_key(self, frame):
        item = self.mapping(frame)
        return (self.id, tuple(s["tick"] for s in item["sources"]), tuple(item["fade"] or ()))


def timeline(config, assets):
    scenes = [Scene.load(row, assets) for row in config["scenes"]]
    if not scenes or len({s.id for s in scenes}) != len(scenes):
        raise ValueError("CINEMA scene IDs must be unique")
    return scenes


def samples(frames):
    return frames * SAMPLES_PER_FRAME


def audio_track(destination, scenes, audio_base):
    """Write a fixed-length stereo mix in bounded chunks; PCM sources start at each scene."""
    with wave_open(str(destination), "wb") as mix:
        mix.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for scene in scenes:
            from contextlib import ExitStack

            with ExitStack() as resources:
                sources = []
                for spec in scene.audio.values():
                    source = resources.enter_context(
                        wave_open(str(source_path(audio_base, spec["path"])), "rb")
                    )
                    if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
                        2,
                        2,
                        SAMPLE_RATE,
                    ):
                        raise ValueError("audio source must be 48 kHz stereo signed PCM16")
                    gain = float(spec.get("gain", 1))
                    if not np.isfinite(gain) or not 0 <= gain <= 4:
                        raise ValueError("invalid audio mix gain")
                    sources.append((source, gain))
                remaining = samples(scene.frames)
                while remaining:
                    count = min(remaining, SAMPLE_RATE)
                    data = np.zeros(count * 2, dtype=np.float32)
                    for source, gain in sources:
                        block = np.frombuffer(source.readframes(count), dtype="<i2")
                        data[: len(block)] += gain * block
                    mix.writeframesraw(data.clip(-32768, 32767).astype("<i2").tobytes())
                    remaining -= count


def subtitle_lines(text, measure, width):
    """Wrap single-byte words and Japanese glyphs with the same measured pixel bound."""
    if not text:
        return []
    lines, current = [], ""
    for token in text:
        if token == "\n" or (current and measure(current + token) > width):
            if " " in current and token not in (" ", "\n"):
                head, _, carry = current.rpartition(" ")
                lines.append(head)
                current = carry
            else:
                lines.append(current.rstrip())
                current = ""
        if token != "\n":
            current += token
    if current:
        lines.append(current.rstrip())
    return lines
