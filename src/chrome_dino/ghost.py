"""Synchronize independent native runs and composite their recorded Dino poses."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

FADE_TICKS = 18
IMPACT_FADE_TICKS = 54
IMPACT_MARK_TICKS = 24
IMPACT_POPUP_TICKS = 36
WORLD = ("tick", "speed", "distance", "score", "night", "obstacles")


def signature(state):
    """The ordered, complete obstacle list includes x, geometry, altitude and speed offset."""
    return tuple(state[key] for key in WORLD)


def compare_world(reference, frames):
    """Return the last matching tick and the differing fields at the first mismatch."""
    for expected, actual in zip(reference, frames):
        r = expected["state"]
        s = actual["state"]
        delta = [key for key in WORLD if r[key] != s[key]]
        if delta:
            return s["tick"] - 1, delta
    if len(frames) > len(reference):
        raise ValueError("reference background ends before a participating run")
    return frames[-1]["state"]["tick"], []


def require_matched(reference, frames):
    if not frames or len(frames) > len(reference):
        raise ValueError("participant requires common background coverage for every recorded tick")
    for tick, row in enumerate(frames):
        if row["state"]["tick"] != tick:
            raise ValueError("participant recording is missing an integer tick")
    terminal = frames[-1]["state"]
    live = frames[:-1] if terminal["crashed"] else frames
    last, differing = compare_world(reference, live)
    if differing:
        raise ValueError(f"native course diverges at tick {last + 1}: {', '.join(differing)}")
    if any(row["state"]["crashed"] for row in frames[:-1]):
        raise ValueError("participant continues after a native collision")
    if terminal["crashed"]:
        expected = reference[last + 1]["state"]
        if any(terminal[key] != expected[key] for key in ("tick", "night", "obstacles")):
            raise ValueError("collision geometry or night state differs from the common world")
        frozen = ("speed", "distance", "score")
        if any(terminal[key] != live[-1]["state"][key] for key in frozen):
            raise ValueError("collision counters differ from the last live state")
    return last


@dataclass(frozen=True)
class VisiblePose:
    frame: dict
    opacity: float


def at_tick(frames, tick, opacity, fade_ticks=FADE_TICKS):
    last = frames[-1]["state"]["tick"]
    if tick < last or (tick == last and not frames[-1]["state"]["crashed"]):
        return VisiblePose(frames[tick], opacity)
    if frames[-1]["state"]["crashed"] and last <= tick < last + fade_ticks:
        return VisiblePose(frames[-1], opacity * (1 - (tick - last) / fade_ticks))
    return None


@dataclass(frozen=True)
class Collision:
    tick: int
    count: int
    markers: tuple[tuple[float, float], ...]


def collisions(actors):
    locations = {}
    for record, frames in actors.values():
        if record["reason"] != "collision":
            continue
        _, x, y, width, height, _ = frames[-1]["poses"][-1]
        locations.setdefault(record["ticks"], []).append((x + width / 2, y + height / 2))
    result = {}
    for tick, points in sorted(locations.items()):
        clusters = []
        for x, y in points:
            match = next(
                (c for c in clusters if (x - c[0][0]) ** 2 + (y - c[0][1]) ** 2 <= 26**2), None
            )
            if match is None:
                clusters.append([(x, y)])
            else:
                match.append((x, y))
        markers = tuple(
            (sum(x for x, _ in cluster) / len(cluster), sum(y for _, y in cluster) / len(cluster))
            for cluster in clusters
        )
        result[tick] = Collision(tick, len(points), markers)
    return result


def impact_opacity(age):
    # A single dim pulse between two brighter moments, followed by the remainder of the fade.
    pulse = 0.55 if 6 <= age < 12 else 1.0
    return 0.92 * pulse * (1 - age / IMPACT_FADE_TICKS)


class Sprites:
    def __init__(self, folder: Path):
        self.folder = folder
        self.tile = lru_cache(maxsize=256)(self.tile)

    def tile(self, cell, size, color, dark, opacity):
        with Image.open(self.folder / f"{cell}.png") as source:
            sprite = source.convert("RGBA").resize(size, Image.Resampling.NEAREST)
        alpha = sprite.getchannel("A")
        if color:
            sprite = Image.new("RGBA", size, color)
        elif dark:
            sprite = ImageOps.invert(sprite.convert("RGB")).convert("RGBA")
        sprite.putalpha(alpha.point(lambda a: round(a * opacity)))
        return sprite

    def paint(self, canvas, poses, *, color=None, opacity=1, dark=False):
        for cell, x, y, w, h, native_alpha in poses:
            region = self.tile(
                cell, (round(w), round(h)), color, dark, round(opacity * native_alpha, 4)
            )
            canvas.alpha_composite(region, (round(x), round(y)))
