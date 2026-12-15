"""Read-only replay access for deterministic Cinema overlays."""

import json
from functools import lru_cache

import numpy as np
from PIL import Image

from . import cnn_replay
from .cinema import source_path
from .dqn_evaluation import load_weights
from .dqn_training import digest_file
from .genetic_training import read
from .pixel_env import OFFSETS, png_frame


class JsonLines:
    """Keep byte offsets instead of retaining long episodes or activation arrays."""

    def __init__(self, path, count):
        self.path = path
        self.offsets = []
        with path.open("rb") as stream:
            self.header = json.loads(stream.readline())
            for _ in range(count):
                self.offsets.append(stream.tell())
                if not stream.readline():
                    raise ValueError("JSONL stream ends before its declared tick count")

    def at(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


class Media:
    def __init__(self, base, record):
        self.record = record
        self.kind = record["model_format"]
        self.last = record["verified_ticks"]
        self.frames = source_path(base, record["frames"])
        self.initial = read(source_path(base, record["initial"]))
        self.replay = JsonLines(source_path(base, record["replay"]), self.last)
        self.trace = (
            JsonLines(source_path(base, record["trace"]), self.last) if record["trace"] else None
        )
        self.weights = source_path(base, record["model_path"]) if record["model_path"] else None
        if self.weights and digest_file(self.weights) != record["model_sha256"]:
            raise ValueError(f"CINEMA weight digest differs for {record['id']}")
        self.model = self.checkpoint = None
        if self.kind in ("pixel_cnn", "fixed_ga", "fixed_mlp"):
            self.model, self.checkpoint = load_weights(self.weights)
        elif self.kind == "variable_neat":
            self.checkpoint = read(self.weights)
        self.state = lru_cache(maxsize=6)(self.state)
        self.network = lru_cache(maxsize=6)(self.network)
        self.rgb = lru_cache(maxsize=4)(self.rgb)
        self.gray = lru_cache(maxsize=20)(self.gray)
        self.cnn = lru_cache(maxsize=2)(self.cnn)

    def state(self, tick):
        if tick == 0:
            return self.initial
        row = self.replay.at(tick - 1)
        if row["tick"] != tick or row["state"]["tick"] != tick:
            raise ValueError("native game state is out of phase with the output frame")
        return row["state"]

    def network(self, tick):
        if self.trace is None or tick == self.last:
            return None
        row = self.trace.at(tick)
        if row.get("frame") != tick:
            raise ValueError("network activations do not belong to this pre-action tick")
        return row

    def path(self, tick):
        return self.frames / f"frame_{tick:08d}.png"

    def rgb(self, tick, size):
        with Image.open(self.path(tick)) as original:
            return original.convert("RGB").resize(size, Image.Resampling.NEAREST)

    def gray(self, tick):
        return png_frame(self.path(tick).read_bytes())

    def cnn(self, tick):
        frames = tuple(max(0, tick - offset) for offset in OFFSETS)
        stack = np.stack([self.gray(i) for i in frames])
        if tick == self.last:
            return stack, None
        record = self.network(tick)
        layers = cnn_replay.activations(self.model, stack)
        proof = dict(zip(cnn_replay.LAYERS, map(cnn_replay.sha, layers), strict=True))
        if (
            record["stack_frames"] != list(frames)
            or record["stack_sha256"] != cnn_replay.sha(stack)
            or record["activations_sha256"] != proof
            or record["q"] != layers[-1].tolist()
            or record["greedy"] != int(layers[-1].argmax())
        ):
            raise ValueError(f"PNG and recorded CNN activations differ at tick {tick}")
        if record["decision"]["action"] != self.action(tick, record):
            raise ValueError("CNN action differs from its native input")
        return stack, layers

    def action(self, tick, row=None):
        if tick == self.last:
            return None
        keys = self.replay.at(tick)["input"]
        if keys["jump"] and keys["down"]:
            raise ValueError("expected one of the three frozen evaluation actions")
        actual = int(keys["jump"]) + 2 * int(keys["down"])
        decision = row or self.network(tick)
        if decision:
            recorded = decision.get("action", decision.get("decision", {}).get("action"))
            if recorded != actual:
                raise ValueError("visualized action differs from the native input")
        return actual
