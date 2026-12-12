"""Versioned JSONL playback with optional per-frame snapshots."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self
from uuid import uuid4

from . import ENV_VERSION
from .config import ExperimentConfig, end_reason, step_reward
from .controls import ACTION_KEYS, Action
from .simulation import FPS, GameState, Keys, Simulator

SCHEMA = "mesa-runner-replay"
SCHEMA_VERSION = 1


def _json(value: dict) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _state_hash(state: GameState) -> str:
    return hashlib.sha256(_json(state.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ReplayMetadata:
    experiment_id: str
    seed: int
    config: ExperimentConfig
    input_mode: str
    snapshots: bool
    initial_high_score: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a nonempty string")
        if type(self.seed) is not int or self.seed < 0 or type(self.snapshots) is not bool:
            raise ValueError("invalid seed or snapshot flag")
        if self.input_mode not in ("agent", "keyboard"):
            raise ValueError("input_mode must be agent or keyboard")
        if type(self.initial_high_score) is not int or self.initial_high_score < 0:
            raise ValueError("initial_high_score must be a nonnegative integer")

    def header(self) -> dict:
        return {
            "record": "header",
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "environment": ENV_VERSION,
            "fps": FPS,
            **asdict(self),
        }

    @classmethod
    def from_header(cls, header: dict) -> "ReplayMetadata":
        fields = dict(header)
        expected = {
            "record": "header",
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "environment": ENV_VERSION,
            "fps": FPS,
        }
        if any(fields.pop(key, None) != value for key, value in expected.items()):
            raise ValueError("incompatible replay header")
        fields["config"] = ExperimentConfig.from_mapping(**fields["config"])
        return cls(**fields)


class ReplayWriter:
    """One episode per file. Context exit discards recordings without a footer."""

    def __init__(self, path: str | Path, metadata: ReplayMetadata) -> None:
        self.path = Path(path)
        self.metadata = metadata
        self._last_state = GameState()
        self._temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        self._actions = hashlib.sha256()
        self._reward_total = 0.0
        self._file = None

    def __enter__(self) -> Self:
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._temporary.open("x", encoding="utf-8", newline="\n")
        try:
            self._write(self.metadata.header())
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _write(self, record: dict) -> str:
        if self._file is None:
            raise RuntimeError("open the recorder using a context manager")
        line = _json(record) + "\n"
        self._file.write(line)
        return line

    def append(self, action: Action | Keys, state: GameState) -> None:
        if state.frame != self._last_state.frame + 1 or end_reason(
            self._last_state, self.metadata.config
        ):
            raise ValueError("record each step in order and stop at episode end")
        if self.metadata.input_mode == "agent" and isinstance(action, Action):
            value = int(action)
        elif self.metadata.input_mode == "keyboard" and isinstance(action, Keys):
            value = asdict(action)
        else:
            raise TypeError("input does not match replay input mode")
        record = {"record": "step", "frame": state.frame, "action": value}
        reward = step_reward(state, self._last_state.distance, self.metadata.config.reward)
        if self.metadata.snapshots:
            record["state"] = state.to_dict()
            record["score"] = state.score
            record["reward"] = reward
        self._actions.update(self._write(record).encode("utf-8"))
        self._reward_total += reward
        self._last_state = state

    def finish(self, reason: str) -> None:
        state = self._last_state
        if reason != (end_reason(state, self.metadata.config) or "user_exit"):
            raise ValueError("end reason is inconsistent with episode state")
        self._write(
            {
                "record": "end",
                "frame": state.frame,
                "score": state.score,
                "reason": reason,
                "state_sha256": _state_hash(state),
                "steps_sha256": self._actions.hexdigest(),
                "reward_total": self._reward_total,
            }
        )
        self._file.close()
        self._file = None
        os.link(self._temporary, self.path)

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self._temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class PlaybackFrame:
    state: GameState
    high_score: int
    action: Action | Keys | None = None


class ReplayReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata: ReplayMetadata | None = None
        self.reason: str | None = None
        self.reward_total: float | None = None

    def frames(self):
        """Yield frame zero and each subsequent frame; exhaust to verify the footer."""
        self.reason = None
        self.reward_total = None
        with self.path.open(encoding="utf-8") as file:
            self.metadata = metadata = ReplayMetadata.from_header(json.loads(file.readline()))
            sim = Simulator(metadata.seed)
            high_score = metadata.initial_high_score
            actions = hashlib.sha256()
            reward_total = 0.0
            yield PlaybackFrame(sim.state, high_score)
            for line in file:
                record = json.loads(line)
                if record["record"] == "end":
                    self._verify_end(
                        record, sim.state, metadata.config, actions.hexdigest(), reward_total
                    )
                    if file.read(1):
                        raise ValueError("unexpected content after replay footer")
                    self.reason = record["reason"]
                    self.reward_total = reward_total
                    return
                if (
                    record["record"] != "step"
                    or record["frame"] != sim.state.frame + 1
                    or end_reason(sim.state, metadata.config)
                ):
                    raise ValueError("replay steps out of order or after episode end")
                action, keys = self._decode(record["action"], metadata.input_mode)
                previous_distance = sim.state.distance
                state = sim.step(keys)
                reward = step_reward(state, previous_distance, metadata.config.reward)
                if metadata.snapshots and (
                    record.get("state") != json.loads(_json(state.to_dict()))
                    or record.get("score") != state.score
                    or record.get("reward") != reward
                ):
                    raise ValueError(f"snapshot mismatch at frame {state.frame}")
                actions.update((_json(record) + "\n").encode("utf-8"))
                reward_total += reward
                high_score = max(high_score, state.score)
                yield PlaybackFrame(state, high_score, action)
        raise ValueError("missing replay footer")

    @staticmethod
    def _decode(value, mode: str) -> tuple[Action | Keys, Keys]:
        if mode == "agent" and type(value) is int:
            action = Action(value)
            return action, ACTION_KEYS[action]
        if (
            mode == "keyboard"
            and isinstance(value, dict)
            and (
                value.keys() == {"jump", "down"}
                and all(type(item) is bool for item in value.values())
            )
        ):
            keys = Keys(**value)
            return keys, keys
        raise ValueError("invalid replay action")

    @staticmethod
    def _verify_end(
        record: dict,
        state: GameState,
        config: ExperimentConfig,
        digest: str,
        reward_total: float,
    ) -> None:
        if (
            record.get("frame") != state.frame
            or record.get("score") != state.score
            or record.get("reason") != (end_reason(state, config) or "user_exit")
            or record.get("state_sha256") != _state_hash(state)
            or record.get("steps_sha256") != digest
            or record.get("reward_total") != reward_total
        ):
            raise ValueError("replay footer does not match playback")


def export_png_frames(reader: ReplayReader, output: str | Path, *, debug: bool = False) -> int:
    """Publish a verified frame sequence suitable for encoding at FPS."""
    from .rendering import Renderer

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        frames = Path(temporary) / "frames"
        frames.mkdir()
        with Renderer() as renderer:
            for count, frame in enumerate(reader.frames(), 1):
                renderer.draw(frame.state, frame.high_score, debug=debug)
                renderer.save(frames / f"frame_{frame.state.frame:08d}.png")
        frames.rename(output)
    return count
