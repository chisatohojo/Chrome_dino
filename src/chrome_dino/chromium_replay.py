"""Record and replay a native Chrome episode with build and trajectory validation."""

import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from . import CHROMIUM_ENV_ID, CHROMIUM_ENV_VERSION
from .chromium_browser import FPS
from .chromium_env import ChromiumEnv
from .chromium_observation import OBSERVATION_VERSION
from .config import ExperimentConfig
from .simulation import Keys

FORMAT = {
    "schema": "chrome-dino-native-replay",
    "schema_version": 1,
    "environment_id": CHROMIUM_ENV_ID,
    "environment": CHROMIUM_ENV_VERSION,
    "observation": OBSERVATION_VERSION,
    "fps": FPS,
}


def _encode(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


class _Trajectory:
    def __init__(self, state: dict) -> None:
        self.hash = hashlib.sha256()
        self.state = state
        self.reward = 0.0
        self.reason = "user_exit"
        self.hash.update(_encode(state).encode())

    def append(self, state: dict, reward: float, reason: str | None) -> None:
        if state["tick"] != self.state["tick"] + 1 or self.reason != "user_exit":
            raise ValueError("native replay steps must be consecutive and within one episode")
        self.state = state
        self.hash.update(_encode(state).encode())
        self.reward += reward
        self.reason = reason or "user_exit"

    def footer(self) -> dict:
        return {
            "record": "end",
            "tick": self.state["tick"],
            "score": self.state["score"],
            "reward": self.reward,
            "reason": self.reason,
            "trajectory_sha256": self.hash.hexdigest(),
        }


@contextmanager
def record_episode(path: str | Path, env: ChromiumEnv, *, snapshots: bool = False):
    """Yield a recorded step function for a freshly reset environment."""
    if env.state is None or env.state["tick"] != 0:
        raise ValueError("reset the native environment before recording")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trajectory = _Trajectory(env.state)
    with TemporaryDirectory(dir=path.parent) as root:
        temporary = Path(root) / "episode.jsonl"
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            output.write(
                _encode(
                    {
                        **FORMAT,
                        "record": "header",
                        "seed": env.episode_seed,
                        "browser": env.backend.identity,
                        "config": asdict(env.config),
                        "snapshots": snapshots,
                    }
                )
            )

            def step(keys: Keys):
                result = env.step_keys(keys)
                trajectory.append(env.state, result[1], result[-1]["end_reason"])
                row = {"record": "step", "tick": env.state["tick"], "input": asdict(keys)}
                if snapshots:
                    row["state"] = env.state
                output.write(_encode(row))
                return result

            yield step
            if trajectory.state != env.state:
                raise ValueError("the environment advanced outside the recorded step function")
            output.write(_encode(trajectory.footer()))
        os.link(temporary, path)


def verify_replay(
    path: str | Path,
    *,
    executable: str | Path | None = None,
    frames: str | Path | None = None,
    debug: bool = False,
) -> dict:
    destination = Path(frames) if frames is not None else None
    if destination is not None and destination.exists():
        raise FileExistsError(destination)
    with ExitStack() as stack:
        source = stack.enter_context(Path(path).open(encoding="utf-8"))
        header = json.loads(source.readline())
        if header.get("record") != "header" or any(header.get(k) != v for k, v in FORMAT.items()):
            raise ValueError("incompatible native Chrome Dino replay")
        if (
            type(header.get("seed")) is not int
            or header["seed"] < 0
            or type(header.get("snapshots")) is not bool
        ):
            raise ValueError("invalid native replay seed or snapshot flag")
        env = stack.enter_context(
            ChromiumEnv(
                ExperimentConfig.from_mapping(**header["config"]),
                executable=executable,
            )
        )
        env.reset(seed=header["seed"])
        if env.backend.identity != header.get("browser"):
            raise ValueError("Chrome build differs from the recorded browser")
        trajectory = _Trajectory(env.state)

        temporary = None
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            root = stack.enter_context(TemporaryDirectory(dir=destination.parent))
            temporary = Path(root) / "frames"
            temporary.mkdir()
            (temporary / "frame_00000000.png").write_bytes(env.png(debug=debug))
        for line in source:
            row = json.loads(line)
            if row.get("record") == "end":
                if row != trajectory.footer() or source.read(1):
                    raise ValueError("native replay footer or trajectory does not match playback")
                if temporary is not None:
                    temporary.rename(destination)
                return row
            if row.get("record") != "step" or row.get("tick") != env.state["tick"] + 1:
                raise ValueError("invalid native replay step")
            _, reward, _, _, info = env.step_keys(Keys(**row["input"]))
            trajectory.append(env.state, reward, info["end_reason"])
            if header["snapshots"] and row.get("state") != env.state:
                raise ValueError(f"native replay state differs at tick {env.state['tick']}")
            if temporary is not None:
                (temporary / f"frame_{env.state['tick']:08d}.png").write_bytes(env.png(debug=debug))
        raise ValueError("missing native replay footer")
