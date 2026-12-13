"""Replay-aligned node activations for variable-topology NEAT models."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from .chromium_replay import record_episode, verify_replay
from .controls import ACTION_KEYS
from .dqn_training import digest_file, write_event
from .evaluation import locked_env, save_json
from .neat_training import load_model
from .simulation import Keys

SCHEMA = "neat-node-trace-v1"


def header(weights, model, seed):
    return {
        "kind": "header",
        "schema": SCHEMA,
        "model_sha256": digest_file(weights),
        "seed": seed,
        "generation": model["generation"],
        "individual": model["individual"],
        "source_graph": model["graph"],
        "checkpoint_step": model["step"],
    }


def measured_frame(policy, observation, state):
    activations, scores = policy.trace(observation)
    return {
        "kind": "frame",
        "frame": state["tick"],
        "observation": observation.tolist(),
        "nodes": activations,
        "action_scores": scores,
        "action": max(range(3), key=scores.__getitem__),
        "score": state["score"],
        "alive": not state["crashed"],
    }


def verify(path, weights):
    policy, model = load_model(weights)
    with (
        (path / "trace.jsonl").open(encoding="utf-8") as trace,
        (path / "replay.jsonl").open(encoding="utf-8") as replay,
        locked_env() as env,
    ):
        source = json.loads(next(replay))
        if json.loads(next(trace)) != header(weights, model, source["seed"]):
            raise ValueError("NEAT trace header does not describe the verified model")
        observation, _ = env.reset(seed=source["seed"])
        for line in replay:
            row = json.loads(line)
            if row["record"] == "end":
                final = {
                    "kind": "end",
                    "frame": env.state["tick"],
                    "score": env.state["score"],
                    "alive": not env.state["crashed"],
                }
                if json.loads(next(trace)) != final or trace.read(1):
                    raise ValueError("NEAT trace footer differs")
                return
            expected = measured_frame(policy, observation, env.state)
            if json.loads(next(trace)) != expected or row["input"] != asdict(
                ACTION_KEYS[expected["action"]]
            ):
                raise ValueError("NEAT activation or action differs from its trace")
            observation, _, _, _, _ = env.step_keys(Keys(**row["input"]))
            if env.state != row["state"]:
                raise ValueError("NEAT trace advanced to a different Chrome state")
        raise ValueError("missing NEAT replay footer")


def record(path, weights, seed):
    verified = path / "verified.json"
    if verified.exists():
        result = json.loads(verified.read_text(encoding="utf-8"))
        if result["model_sha256"] != digest_file(weights) or result["seed"] != seed:
            raise ValueError("existing NEAT replay has different provenance")
        return result
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{path.name}-incomplete-", dir=path.parent))
    policy, model = load_model(weights)
    with locked_env() as env:
        observation, _ = env.reset(seed=seed)
        with (
            record_episode(staging / "replay.jsonl", env, snapshots=True) as step,
            (staging / "trace.jsonl").open("x", encoding="utf-8") as trace,
        ):
            write_event(trace, header(weights, model, seed))
            while True:
                frame = measured_frame(policy, observation, env.state)
                write_event(trace, frame)
                observation, _, term, trunc, _ = step(ACTION_KEYS[frame["action"]])
                if term or trunc:
                    write_event(
                        trace,
                        {
                            "kind": "end",
                            "frame": env.state["tick"],
                            "score": env.state["score"],
                            "alive": not term,
                        },
                    )
                    break
    verify(staging, weights)
    result = verify_replay(staging / "replay.jsonl")
    result.update(model_sha256=digest_file(weights), seed=seed)
    save_json(staging / "verified.json", result)
    staging.rename(path)
    return result
