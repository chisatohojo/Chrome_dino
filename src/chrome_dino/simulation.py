"""Fixed-step Mesa Runner rules, independent of rendering and Gymnasium."""

import json
import random
import secrets
import tempfile
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path

from . import ENV_VERSION

FPS = 60
DT = 1 / FPS
WIDTH, HEIGHT = 840, 360
GROUND_Y = 278
RUNNER_X = 105
RUNNER_WIDTH = 50
STANDING_HEIGHT = 48
DUCK_HEIGHT = 23
START_SPEED, MAX_SPEED, ACCELERATION = 330.0, 690.0, 12.0
GRAVITY = 1560.0
BASE_LAUNCH_SPEED = 515.0
RELEASE_HEIGHT, RELEASE_SPEED = 28.0, 165.0
DIVE_SPEED, DIVE_GRAVITY = 555.0, 1940.0
START_CLEAR_FRAMES = 132
NIGHT_PERIOD, NIGHT_LENGTH = 420, 140
PIXELS_PER_POINT = 12


class Kind(IntEnum):
    SMALL_CACTUS = 1
    TALL_CACTUS = 2
    PTEROSAUR = 3


@dataclass(frozen=True, slots=True)
class Keys:
    """Held inputs sampled once per simulation frame."""

    jump: bool = False
    down: bool = False


@dataclass(frozen=True, slots=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    def moved(self, dx: float, dy: float) -> "Box":
        return Box(self.x + dx, self.y + dy, self.w, self.h)

    def overlaps(self, other: "Box") -> bool:
        return (
            self.x < other.x + other.w
            and other.x < self.x + self.w
            and self.y < other.y + other.h
            and other.y < self.y + self.h
        )


@dataclass(frozen=True, slots=True)
class Shape:
    width: int
    height: int
    boxes: tuple[Box, ...]
    unlock: int
    pair_at: int


SHAPES = {
    Kind.SMALL_CACTUS: Shape(26, 34, (Box(10, 1, 8, 33), Box(3, 12, 19, 11)), 0, 380),
    Kind.TALL_CACTUS: Shape(34, 54, (Box(13, 2, 10, 52), Box(4, 18, 26, 15)), 360, 465),
    Kind.PTEROSAUR: Shape(54, 32, (Box(5, 13, 32, 10), Box(26, 9, 21, 15)), 435, 999),
}
BIRD_CLEARANCES = (0, 17, 53)
BIRD_OFFSETS = (-36, 42)
STANDING_BOXES = (Box(28, 4, 19, 18), Box(10, 19, 31, 19), Box(16, 37, 19, 11))
DUCKING_BOXES = (Box(9, 9, 37, 13), Box(37, 5, 13, 12))


@dataclass(frozen=True, slots=True)
class Runner:
    height: float = 0.0
    velocity: float = 0.0
    ducking: bool = False
    diving: bool = False

    @property
    def jumping(self) -> bool:
        return self.height > 0

    def boxes(self) -> tuple[Box, ...]:
        if self.ducking:
            return tuple(box.moved(RUNNER_X, GROUND_Y - DUCK_HEIGHT) for box in DUCKING_BOXES)
        top = GROUND_Y - STANDING_HEIGHT - self.height
        return tuple(box.moved(RUNNER_X, top) for box in STANDING_BOXES)


@dataclass(frozen=True, slots=True)
class Obstacle:
    kind: Kind
    x: float
    clearance: int
    count: int
    speed_offset: int
    gap: float

    @property
    def width(self) -> int:
        return SHAPES[self.kind].width * self.count

    @property
    def height(self) -> int:
        return SHAPES[self.kind].height

    @property
    def y(self) -> int:
        return GROUND_Y - self.height - self.clearance

    def boxes(self) -> tuple[Box, ...]:
        shape = SHAPES[self.kind]
        return tuple(
            box.moved(self.x + index * shape.width, self.y)
            for index in range(self.count)
            for box in shape.boxes
        )


@dataclass(frozen=True, slots=True)
class GameState:
    frame: int = 0
    speed: float = START_SPEED
    distance: float = 0.0
    runner: Runner = Runner()
    obstacles: tuple[Obstacle, ...] = ()
    crashed: bool = False

    @property
    def score(self) -> int:
        return int(self.distance / PIXELS_PER_POINT)

    @property
    def night(self) -> bool:
        return self.score % NIGHT_PERIOD >= NIGHT_PERIOD - NIGHT_LENGTH

    def upcoming(self):
        return (
            obstacle
            for obstacle in self.obstacles
            if obstacle.x < WIDTH and obstacle.x + obstacle.width > RUNNER_X
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _advance_runner(runner: Runner, keys: Keys, previous: Keys, speed: float) -> Runner:
    velocity = runner.velocity
    if not runner.jumping:
        if not keys.jump or previous.jump or keys.down:
            return Runner(ducking=keys.down)
        velocity = BASE_LAUNCH_SPEED + (speed - START_SPEED) * 0.10

    diving = runner.diving
    if keys.down and not previous.down:
        velocity = min(velocity, -DIVE_SPEED)
        diving = True
    if not keys.down:
        diving = False
    if not keys.jump and runner.height >= RELEASE_HEIGHT:
        velocity = min(velocity, RELEASE_SPEED)

    gravity = DIVE_GRAVITY if diving else GRAVITY
    height = runner.height + velocity * DT - gravity * DT * DT / 2
    if height <= 0:
        return Runner(ducking=keys.down)
    return Runner(height, velocity - gravity * DT, diving=diving)


def _collides(runner: Runner, obstacles: tuple[Obstacle, ...]) -> bool:
    runner_boxes = ()
    for obstacle in obstacles:
        if obstacle.x >= RUNNER_X + RUNNER_WIDTH:
            break
        if obstacle.x + obstacle.width <= RUNNER_X:
            continue
        if not runner_boxes:
            runner_boxes = runner.boxes()
        if any(a.overlaps(b) for b in obstacle.boxes() for a in runner_boxes):
            return True
    return False


class Simulator:
    """One deterministic 60 Hz episode with a privately seeded obstacle generator."""

    def __init__(self, seed: int | None = None) -> None:
        self.reset(seed)

    def reset(self, seed: int | None = None) -> GameState:
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed must be a nonnegative integer")
        self.seed = secrets.randbits(64) if seed is None else seed
        self._rng = random.Random(self.seed)
        self._keys = Keys()
        self._last_kind: Kind | None = None
        self._streak = 0
        self.state = GameState()
        return self.state

    def _spawn(self, speed: float) -> Obstacle:
        kinds = [
            kind
            for kind, shape in SHAPES.items()
            if speed >= shape.unlock and (kind != self._last_kind or self._streak < 2)
        ]
        if not kinds:  # Before a second kind unlocks, allow further small cacti.
            kinds = [Kind.SMALL_CACTUS]
        kind = self._rng.choice(kinds)
        self._streak = self._streak + 1 if kind == self._last_kind else 1
        self._last_kind = kind
        shape = SHAPES[kind]
        count = self._rng.randint(1, 2) if speed >= shape.pair_at else 1
        clearance, offset = 0, 0
        if kind == Kind.PTEROSAUR:
            clearance = self._rng.choice(BIRD_CLEARANCES)
            offset = self._rng.choice(BIRD_OFFSETS)
        gap = speed * self._rng.uniform(0.72, 1.12) + (count - 1) * 32
        return Obstacle(kind, float(WIDTH), clearance, count, offset, gap)

    def step(self, keys: Keys = Keys()) -> GameState:
        state = self.state
        if state.crashed:
            raise RuntimeError("reset the simulator after a collision")
        frame, speed = state.frame + 1, state.speed
        runner = _advance_runner(state.runner, keys, self._keys, speed)
        self._keys = keys
        moved = (
            Obstacle(
                o.kind,
                o.x - (speed + o.speed_offset) * DT,
                o.clearance,
                o.count,
                o.speed_offset,
                o.gap,
            )
            for o in state.obstacles
        )
        obstacles = tuple(o for o in moved if o.x + o.width > 0)
        if frame >= START_CLEAR_FRAMES and (
            not obstacles or obstacles[-1].x + obstacles[-1].width + obstacles[-1].gap <= WIDTH
        ):
            obstacles += (self._spawn(speed),)
        crashed = _collides(runner, obstacles)
        if crashed:
            self.state = GameState(frame, speed, state.distance, runner, obstacles, True)
        else:
            self.state = GameState(
                frame,
                min(MAX_SPEED, speed + ACCELERATION * DT),
                state.distance + speed * DT,
                runner,
                obstacles,
            )
        return self.state

    def checkpoint(self) -> dict:
        """Full resume state. Only use for persistence and debugging."""
        return {
            "environment": ENV_VERSION,
            "format": 1,
            "seed": self.seed,
            "state": self.state.to_dict(),
            "keys": asdict(self._keys),
            "last_kind": self._last_kind,
            "streak": self._streak,
            "rng": self._rng.getstate(),
        }

    def restore(self, checkpoint: dict) -> GameState:
        if checkpoint.get("format") != 1 or checkpoint.get("environment") != ENV_VERSION:
            raise ValueError("incompatible simulation checkpoint")
        fields = dict(checkpoint["state"])
        fields["runner"] = Runner(**fields["runner"])
        fields["obstacles"] = tuple(
            Obstacle(**(o | {"kind": Kind(o["kind"])})) for o in fields["obstacles"]
        )
        state = GameState(**fields)
        keys = Keys(**checkpoint["keys"])
        kind = Kind(checkpoint["last_kind"]) if checkpoint["last_kind"] is not None else None
        version, numbers, cached = checkpoint["rng"]
        rng = random.Random(0)
        rng.setstate((version, tuple(numbers), cached))
        self.state = state
        self.seed = checkpoint["seed"]
        self._keys, self._last_kind, self._streak = keys, kind, checkpoint["streak"]
        self._rng = rng
        return state

    def save(self, path: str | Path) -> None:
        path = Path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / "checkpoint.json"
            temporary.write_text(json.dumps(self.checkpoint(), allow_nan=False), encoding="utf-8")
            temporary.replace(path)

    def load(self, path: str | Path) -> GameState:
        return self.restore(json.loads(Path(path).read_text(encoding="utf-8")))
