"""Record and replay native frames, input stacks, and image-policy activations."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from . import CHROMIUM_ENV_VERSION, PIXEL_ENV_ID
from .chromium_replay import record_episode, verify_replay
from .cnn import ARCHITECTURE, PixelQNetwork
from .controls import ACTION_KEYS
from .dqn_evaluation import TracePolicy
from .dqn_training import digest_file, write_event
from .evaluation import EXPECTED_BUILD, save_json
from .genetic_training import read
from .pixel_env import OFFSETS, PIXEL_VERSION, STACK, locked_pixel_env, png_frame
from .simulation import Keys

SCHEMA = "cnn-native-trace-v1"
LAYERS = ("conv1", "conv2", "conv3", "fc64", "q")


def load_pixels(weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    return model_from_checkpoint(checkpoint), checkpoint


def model_from_checkpoint(checkpoint):
    meta = checkpoint["manifest"]
    expected = {
        "environment": PIXEL_ENV_ID,
        "environment_version": CHROMIUM_ENV_VERSION,
        "architecture": ARCHITECTURE,
        "observation": PIXEL_VERSION,
        "shape": list(STACK),
        "browser": EXPECTED_BUILD,
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError("CNN checkpoint uses a different image pipeline or browser")
    with torch.random.fork_rng(devices=[]):
        model = PixelQNetwork().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["online"])
    return model


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@torch.inference_mode()
def activations(model, stack):
    return [x[0].contiguous().numpy() for x in model.activations(torch.from_numpy(stack[None]))]


def state_measurements(model, stack, tick):
    arrays = activations(model, stack)
    return {
        "kind": "frame",
        "frame": tick,
        "stack_frames": [max(0, tick - offset) for offset in OFFSETS],
        "stack_sha256": sha(stack),
        "activations_sha256": dict(zip(LAYERS, map(sha, arrays), strict=True)),
        "fc64": arrays[-2].tolist(),
        "q": arrays[-1].tolist(),
    }


def replay_policy(header):
    return TracePolicy(header["rng_seed"], header["epsilon"], header["hold_range"])


def frame_file(path, tick):
    return path / "png" / f"frame_{tick:08d}.png"


def put_frame(path, env, stack):
    file = frame_file(path, env.state["tick"])
    original = env.png()
    np.testing.assert_array_equal(png_frame(original), stack[-1])
    file.write_bytes(original)


def record(path, weights, seed, *, epsilon=0.0, rng_seed=9317):
    destination = path / "verified.json"
    checksum = digest_file(weights)
    if destination.is_file():
        result = read(destination)
        if (result["weights_sha256"], result["seed"], result["epsilon"]) != (
            checksum,
            seed,
            epsilon,
        ):
            raise ValueError("cached CNN replay provenance differs")
        return result
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{path.name}-incomplete-", dir=path.parent))
    (staging / "png").mkdir()
    model, checkpoint = load_pixels(weights)
    config = checkpoint["manifest"]["dqn"]
    header = {
        "kind": "header",
        "schema": SCHEMA,
        "weights_sha256": checksum,
        "seed": seed,
        "checkpoint_step": checkpoint["step"],
        "epsilon": epsilon,
        "rng_seed": rng_seed,
        "hold_range": [config["hold_min"], config["hold_max"]] if epsilon else None,
        "frame_rate": 60,
        "phase": checkpoint["manifest"]["experiment"],
    }
    policy = replay_policy(header)
    with locked_pixel_env() as env:
        observation, _ = env.reset(seed=seed)
        with (
            record_episode(staging / "replay.jsonl", env, snapshots=True) as step,
            (staging / "trace.jsonl").open("x", encoding="utf-8") as log,
        ):
            write_event(log, header)
            while True:
                put_frame(staging, env, observation)
                row = state_measurements(model, observation, env.state["tick"])
                greedy = int(np.argmax(row["q"]))
                decision = policy.decide(greedy)
                write_event(
                    log,
                    {
                        **row,
                        "greedy": greedy,
                        "decision": decision._asdict(),
                        "score": env.state["score"],
                        "night": env.state["night"],
                    },
                )
                observation, _, term, trunc, _ = step(ACTION_KEYS[decision.action])
                if term or trunc:
                    put_frame(staging, env, observation)
                    write_event(
                        log,
                        {
                            "kind": "end",
                            "frame": env.state["tick"],
                            "stack_sha256": sha(observation),
                        },
                    )
                    break
    verify(staging, weights)
    result = verify_replay(staging / "replay.jsonl")
    proof = {
        **result,
        "weights_sha256": checksum,
        "seed": seed,
        "epsilon": epsilon,
        "png_frames": result["tick"] + 1,
    }
    save_json(staging / "verified.json", proof)
    staging.rename(path)
    return proof


def verify(path, weights):
    model, checkpoint = load_pixels(weights)
    with (
        (path / "trace.jsonl").open(encoding="utf-8") as trace,
        (path / "replay.jsonl").open(encoding="utf-8") as replay,
        locked_pixel_env() as env,
    ):
        header, source = json.loads(next(trace)), json.loads(next(replay))
        if (
            header["schema"],
            header["weights_sha256"],
            header["seed"],
            header["checkpoint_step"],
        ) != (
            SCHEMA,
            digest_file(weights),
            source["seed"],
            checkpoint["step"],
        ):
            raise ValueError("CNN trace provenance differs")
        policy = replay_policy(header)
        observation, _ = env.reset(seed=source["seed"])
        frames = []
        for data in replay:
            row = json.loads(data)
            tick = env.state["tick"]
            frames.append(png_frame(frame_file(path, tick).read_bytes()))
            reconstructed = np.stack([frames[max(0, tick - offset)] for offset in OFFSETS])
            np.testing.assert_array_equal(reconstructed, observation)
            expected = json.loads(next(trace))
            if row["record"] == "end":
                if expected != {
                    "kind": "end",
                    "frame": tick,
                    "stack_sha256": sha(observation),
                } or trace.read(1):
                    raise ValueError("CNN replay footer differs")
                return
            actual = state_measurements(model, reconstructed, tick)
            greedy = int(np.argmax(actual["q"]))
            decision = policy.decide(greedy)
            if expected != {
                **actual,
                "greedy": greedy,
                "decision": decision._asdict(),
                "score": env.state["score"],
                "night": env.state["night"],
            }:
                raise ValueError("CNN activation or action does not reproduce from PNG")
            if row["input"] != asdict(ACTION_KEYS[decision.action]):
                raise ValueError("CNN trace action differs from the native replay")
            observation, _, _, _, _ = env.step_keys(Keys(**row["input"]))
            if env.state != row["state"]:
                raise ValueError("CNN trace native state differs")
    raise ValueError("missing CNN trace footer")
