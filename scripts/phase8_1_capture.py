"""Capture independent fixed-60-Hz Chrome runs and validate their common course."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from phase3_2_train import session
from phase5_train import configure
from phase6_materials import header
from phase8_1_audit import ROOT
from PIL import Image

from chrome_dino.chromium_browser import ChromeDinoBrowser
from chrome_dino.chromium_observation import observe
from chrome_dino.dqn_evaluation import load_weights, network_frame
from chrome_dino.dqn_training import digest_file, digest_state, write_event
from chrome_dino.evaluation import require_build, save_json
from chrome_dino.genetic import GeneticPolicy, gene_hash
from chrome_dino.genetic_training import read
from chrome_dino.ghost import Sprites, require_matched
from chrome_dino.neuroevolution import NeatPolicy, config_from, genome_from_data

COURSE = "OPEN-01"
LIMIT = 5400
POPULATIONS = (
    ("ga93", "phase4-0/GA-C", 93),
    ("ga94", "phase4-0/GA-C", 94),
    ("neat43", "phase4-1/NEAT-B", 43),
    ("neat44", "phase4-1/NEAT-B", 44),
)
NUMERIC = {
    "phase3-3/PER-D": (0, 10000, 500000, 1000000),
    "phase3-3/PER-E": (0, 10000, 500000, 700000, 1000000),
    "phase3-1/HDDQN-D": (1000000,),
}


class GhostBrowser(ChromeDinoBrowser):
    def __init__(self, hidden=False):
        super().__init__()
        try:
            require_build(self.identity)
            self.hidden = hidden
            self.camera = Path("scripts/ghost_canvas.js").read_text(encoding="utf-8")
        except BaseException:
            self.close()
            raise

    def _attach(self, seed):
        return self._call_runner(
            f"function(seed, hidden) {{ ({self.camera})(this, hidden); "
            f"return ({self._bridge})(seed, this); }}",
            seed,
            self.hidden,
        )

    def start(self, seed, screenshot=False):
        state = self.reset(seed)
        return {
            "state": state,
            "poses": self.evaluate("ghostCamera.poses()"),
            "png": self.png() if screenshot else None,
        }

    def advance(self, action, screenshot=False):
        keys = json.dumps([action == 1, action == 2])
        row = self.evaluate(f"ghostCamera.advance({keys}, {json.dumps(screenshot)})")
        if row["png"]:
            row["png"] = base64.b64decode(row["png"], validate=True)
        return row

    def sprites(self):
        return {
            k: base64.b64decode(v, validate=True)
            for k, v in self.evaluate("ghostCamera.cells()").items()
        }


def episode_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def development_seed(base):
    sources = read(base / "phase7/manifests/materials.json")["assets"]
    return header(base / sources["dqn-initial"]["replay"])["seed"]


def archive_receipts(path, population=False):
    entries = read(Path("docs/results") / path.split("/")[0] / "checkpoints.json")
    if isinstance(entries, dict):
        entries = [row for table in entries.values() for row in table]
    run = path.split("/")[1]
    prefix = f"{run}/{'full' if population else 'weights'}/"
    return {
        Path(row.get("file", row.get("path"))).name: row["sha256"]
        for row in entries
        if row.get("file", row.get("path")).startswith(prefix)
    }


def load_numeric(base, path, steps, group):
    run = Path(path).name
    receipts = archive_receipts(path)
    for step in steps:
        relative = f"{path}/weights/{step:07}.pt"
        digest = digest_file(base / relative)
        if receipts.get(Path(relative).name) != digest:
            raise ValueError(f"archived checkpoint differs: {run} at {step}")
        model, _ = load_weights(base / relative)
        yield (
            {
                "id": f"{run}-{step:07}",
                "model": run,
                "step": step,
                "population": None,
                "format": "fixed_mlp",
                "model_file": relative,
                "model_sha256": digest,
                "group": group,
            },
            model,
        )


def load_population(base, label, path, generation):
    run = Path(path).name
    metrics_path = f"{path}/generations/{generation:05}.json"
    recorded = read(base / metrics_path)
    relative = f"{path}/full/{recorded['step']:07}-generation.pt"
    expected = archive_receipts(path, population=True).get(Path(relative).name)
    if not expected or digest_file(base / relative) != expected:
        raise ValueError(f"population checkpoint differs: {run} gen {generation}")
    # These are local, audited full checkpoints. Their Python-only training state is read only.
    saved = torch.load(base / relative, map_location="cpu", weights_only=False)
    if saved["generation"] != generation or len(recorded["ranked"]) != 32:
        raise ValueError("population checkpoint has a different generation or size")
    is_ga = "genes" in saved
    neat_config = None if is_ga else config_from(Path("configs/neat.cfg"), 32)
    for row in recorded["ranked"]:
        person = {k: v for k, v in row.items() if k not in ("seed", "sha256")}
        if is_ga:
            genes = saved["genes"][row["index"]].numpy()
            if gene_hash(genes) != row["sha256"]:
                raise ValueError("GA genome differs from its recorded generation")
            model = GeneticPolicy(genes)
        else:
            graph = saved["neat_population"]["genomes"][row["id"]]["graph"]
            if digest_state(graph) != row["sha256"]:
                raise ValueError("NEAT genome differs from its recorded generation")
            model = NeatPolicy(genome_from_data(row["id"], graph), neat_config)
        yield (
            {
                "id": f"{label}-{row['id']}",
                "model": run,
                "step": recorded["step"],
                "population": label,
                "generation": generation,
                "person": person,
                "format": "fixed_ga" if is_ga else "variable_neat",
                "model_file": relative,
                "model_sha256": expected,
                "genome_sha256": row["sha256"],
                "metrics": metrics_path,
                "group": label,
            },
            model,
        )


def policy_frame(model, kind, state, traced):
    obs = observe(state)
    if kind == "variable_neat":
        if not traced:
            return model.act(obs), None
        nodes, scores = model.trace(obs)
        return int(np.argmax(scores)), {"nodes": nodes, "scores": scores}
    if kind == "fixed_ga":
        first, second, scores = model.forward(obs)
        action = int(np.argmax(scores))
        return action, {
            "first": first.tolist(),
            "second": second.tolist(),
            "scores": scores.tolist(),
        } if traced else None
    first, second, scores = network_frame(model, obs)
    return int(np.argmax(scores)), {"first": first, "second": second, "scores": scores}


def record(root, seed, entry):
    spec, model = entry
    path = root / "replays" / f"{spec['id']}.jsonl"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        result = read(receipt)
        if result["model_sha256"] != spec["model_sha256"] or result["record_sha256"] != digest_file(
            path
        ):
            raise ValueError(f"cached Cinéma run differs: {spec['id']}")
        return result
    stage = Path(mkdtemp(prefix=f".{spec['id']}-", dir=path.parent))
    file = stage / "episode.jsonl"
    with GhostBrowser() as browser, file.open("x", encoding="utf-8") as stream:
        frame = browser.start(seed)
        traced = (
            spec["format"] == "fixed_mlp"
            or spec["person"].get("rank", 99) <= 2
            or spec["id"] in {"neat44-1242", "ga94-2950"}
        )
        for tick in range(LIMIT + 1):
            state = frame["state"]
            if state["tick"] != tick or not frame["poses"]:
                raise ValueError("native pose and state do not share the fixed clock")
            stop = state["crashed"] or tick == LIMIT
            action, nn = (
                (None, None) if stop else policy_frame(model, spec["format"], state, traced)
            )
            write_event(
                stream, {"state": state, "poses": frame["poses"], "action": action, "nn": nn}
            )
            if stop:
                break
            frame = browser.advance(action)
        for cell, png in browser.sprites().items():
            (stage / f"{cell}.png").write_bytes(png)
        stream.flush()
        result = {
            **spec,
            "record": path.relative_to(root).as_posix(),
            "record_sha256": digest_file(file),
            "ticks": tick,
            "score": state["score"],
            "reason": "collision" if state["crashed"] else "production_limit",
            "browser": browser.identity,
            "course": COURSE,
            "cells": sorted(p.stem for p in stage.glob("*.png")),
        }
    file.replace(path)
    save_json(receipt, result)
    print(spec["id"], result["score"], tick, result["reason"], flush=True)
    return result


def public_archive_check(root, people):
    assets = read(root.parent / "phase8/manifests/materials.json")["assets"]
    outcomes = []
    for label in ("dqn-initial", "dqn-10k", "dqn-25k", "dqn-c", "dqn-mid", "dqn-end"):
        asset = assets[label]
        name = f"{asset['model_id']}-{asset['training_transitions']:07}"
        person = people[name]
        new = episode_rows(root / person["record"])
        with (root.parent / asset["replay"]).open(encoding="utf-8") as stream:
            next(stream)
            for tick in range(1, len(new)):
                previous = json.loads(next(stream))
                action = new[tick - 1]["action"]
                if new[tick]["state"] != previous["state"] or previous["input"] != {
                    "jump": action == 1,
                    "down": action == 2,
                }:
                    raise ValueError(f"public development replay diverges: {name} tick {tick}")
        outcomes.append({"id": name, "ticks": len(new) - 1, "asset": label})
    return outcomes


def capture_camera(root, seed, anchor, wanted):
    folder = root / "assets/camera"
    receipt = folder / "verified.json"
    if receipt.is_file():
        value = read(receipt)
        if value["id"] != anchor["id"] or value["ticks"] != wanted:
            raise ValueError("the camera receipt belongs to a different native run")
        return value
    stage = Path(mkdtemp(prefix=".camera-", dir=folder.parent))
    frames = episode_rows(root / anchor["record"])
    sampled = {0, 1, 25, 245, 296, 340, 672, wanted // 2, wanted}
    with GhostBrowser(hidden=True) as browser, GhostBrowser() as intact:
        hidden = browser.start(seed, screenshot=True)
        native = intact.start(seed, screenshot=True)
        checked = []
        for tick in range(wanted + 1):
            if (
                hidden["state"] != native["state"]
                or hidden["state"] != frames[tick]["state"]
                or hidden["poses"] != native["poses"]
            ):
                raise ValueError(
                    f"camera changed the native game state or animation at tick {tick}"
                )
            (stage / f"{tick:05}.png").write_bytes(hidden["png"])
            if tick in sampled:
                (stage / f"native-{tick:05}.png").write_bytes(native["png"])
                checked.append(tick)
            if tick < wanted:
                action = frames[tick]["action"]
                hidden = browser.advance(action, screenshot=True)
                native = intact.advance(action, screenshot=(tick + 1 in sampled))
        (stage / "sprites").mkdir()
        for cell, png in browser.sprites().items():
            (stage / "sprites" / f"{cell}.png").write_bytes(png)
    sprites = Sprites(stage / "sprites")
    samples = []
    for tick in checked:
        with Image.open(stage / f"{tick:05}.png") as image:
            composite = image.convert("RGBA")
        sprites.paint(composite, frames[tick]["poses"], dark=frames[tick]["state"]["night"])
        with Image.open(stage / f"native-{tick:05}.png") as image:
            delta = np.abs(
                np.asarray(composite.convert("RGB"), dtype=np.int16)
                - np.asarray(image.convert("RGB"), dtype=np.int16)
            )
        if np.max(delta) > 2:
            raise ValueError(
                f"native pose reconstruction failed at tick {tick} (max {np.max(delta)})"
            )
        samples.append({"tick": tick, "max_pixel_difference": int(np.max(delta))})
    value = {
        "id": anchor["id"],
        "ticks": wanted,
        "samples": samples,
        "course": COURSE,
        "frame_directory": folder.relative_to(root).as_posix(),
        "state_animation_ticks_verified": wanted + 1,
    }
    save_json(stage / "verified.json", value)
    stage.rename(folder)
    return value


def collect_sprites(root):
    directory = root / "assets/sprites"
    directory.mkdir(exist_ok=True)
    for run in (root / "replays").glob(".*"):
        for path in run.glob("*.png"):
            dest = directory / path.name
            if dest.exists() and path.read_bytes() != dest.read_bytes():
                raise ValueError("native sprite cell differs across independent Chrome instances")
            if not dest.exists():
                dest.write_bytes(path.read_bytes())
    return {path.stem: digest_file(path) for path in directory.glob("*.png")}


def stage(root, workers):
    base = root.parent
    seed = development_seed(base)
    dqn = sorted(int(p.stem) for p in (base / "phase2/DQN-C/weights").glob("*.pt"))
    plans = list(load_numeric(base, "phase2/DQN-C", dqn, "dqn"))
    for path, steps in NUMERIC.items():
        plans.extend(load_numeric(base, path, steps, "mixed"))
    for label, path, generation in POPULATIONS:
        plans.extend(load_population(base, label, path, generation))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        people = {row["id"]: row for row in pool.map(partial(record, root, seed), plans)}
    anchors = sorted(
        (row for row in people.values() if row["population"] is None),
        key=lambda r: (-r["ticks"], r["id"]),
    )
    anchor = anchors[0]
    frames = episode_rows(root / anchor["record"])
    groups = {
        "A": [r["id"] for r in people.values() if r["population"] is None],
        "B": [r["id"] for r in people.values() if r["group"] == "dqn"],
        **{
            label: [r["id"] for r in people.values() if r["group"] == label]
            for label, _, _ in POPULATIONS
        },
    }
    for person in people.values():
        recorded = episode_rows(root / person["record"])
        person["common_through_tick"] = require_matched(frames, recorded)
        if person["reason"] == "collision":
            person["collision_geometry_tick"] = person["ticks"]
    archive = public_archive_check(root, people)
    camera = capture_camera(root, seed, anchor, min(anchor["ticks"] - 1, 4320))
    cells = collect_sprites(root)
    save_json(
        root / "manifests/ghosts.json",
        {
            "course": COURSE,
            "fps": 60,
            "people": people,
            "groups": groups,
            "camera": camera,
            "sprites": cells,
            "archive_comparison": archive,
            "match_fields": [
                "tick",
                "speed",
                "distance",
                "score",
                "night",
                "ordered_obstacles_with_geometry_and_speed",
            ],
        },
    )
    print(
        "Common course approved",
        {name: len(ids) for name, ids in groups.items()},
        camera,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    configure()
    with session(args.root):
        stage(args.root, args.workers)
