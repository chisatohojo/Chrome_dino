"""Index verified Phase 1–5 replays for the frozen video roster."""

import json
from collections import defaultdict

from phase6_archive import ARCHIVES

from chrome_dino.dqn_training import digest_file
from chrome_dino.genetic_training import read

FORMATS = {
    "DQN": ("fixed_mlp", "Q values"),
    "DDQN": ("fixed_mlp", "Q values"),
    "HDDQN": ("fixed_mlp", "Q values"),
    "G995": ("fixed_mlp", "Q values"),
    "PER": ("fixed_mlp", "Q values"),
    "GA": ("fixed_ga", "greedy action scores"),
    "NEAT": ("variable_neat", "node activations and greedy action scores"),
    "CNN": ("pixel_cnn", "Conv1–3, FC64 and Q values"),
}


def header(file):
    with file.open(encoding="utf-8") as stream:
        return json.loads(next(stream))


def footer(file):
    with file.open("rb") as stream:
        stream.seek(max(0, file.stat().st_size - 4096))
        value = json.loads(stream.read().splitlines()[-1])
    if value.get("record") != "end":
        raise ValueError(f"incomplete native replay: {file.name}")
    return value


def frame_directory(directory):
    for name in ("png", "frames"):
        path = directory / name
        if path.is_dir() and any(path.glob("*.png")):
            return path
    return None


def video_assets(root, frozen):
    source = root.parent
    roles, paths = defaultdict(list), {}
    for row in read(root / "archive-inventory.json"):
        if "/weights/" in row["path"]:
            paths.setdefault(row["sha256"], row["path"])
    for row in frozen["candidates"]:
        roles[row["sha256"]].append(row["id"])
        if row["path"]:
            paths[row["sha256"]] = row["path"]
    material = []
    for phase in ARCHIVES:
        growth = source / phase / "growth"
        for shot in sorted(growth.rglob("weights/*")):
            if shot.is_file() and shot.suffix in (".pt", ".json"):
                paths.setdefault(digest_file(shot), shot.relative_to(source).as_posix())
        for replay in sorted(growth.rglob("replay.jsonl")):
            directory = replay.parent
            trace = next(
                (
                    directory / name
                    for name in ("nn.jsonl", "trace.jsonl")
                    if (directory / name).is_file()
                ),
                None,
            )
            if trace is None:
                continue
            model = header(trace)
            started = header(replay)
            ending = footer(replay)
            digest = model.get("weights_sha256", model.get("model_sha256"))
            if digest not in paths:
                raise ValueError(f"no exact source model for {trace.relative_to(source)}")
            name = model.get("model", model.get("phase"))
            if name is None:
                name = next((part for part in directory.parts if part.startswith("NEAT-")), "NEAT")
            family = name.split("-")[0]
            kind, activations = FORMATS[family]
            frame_path = frame_directory(directory)
            step = model["checkpoint_step"]
            verified = directory / "verified.json"
            material.append(
                {
                    "model_id": name,
                    "model_format": kind,
                    "model_sha256": digest,
                    "model_path": paths[digest],
                    "frozen_roles": roles[digest],
                    "stage": "untrained" if step == 0 else "historical_training_checkpoint",
                    "training_transitions": step,
                    "generation": model.get("generation"),
                    "episode_score": ending["score"],
                    "end_reason": ending["reason"],
                    "replay": replay.relative_to(source).as_posix(),
                    "game_state_log": replay.relative_to(source).as_posix()
                    if started["snapshots"]
                    else None,
                    "observation": "native luminance stack from PNGs"
                    if kind == "pixel_cnn"
                    else "27 visible float32 values",
                    "trace": trace.relative_to(source).as_posix(),
                    "activation_type": activations,
                    "fps": started["fps"],
                    "frames": frame_path.relative_to(source).as_posix() if frame_path else None,
                    "saved_png_frames": len(list(frame_path.glob("*.png"))) if frame_path else 0,
                    "verified_ticks": ending["tick"],
                    "proof": verified.relative_to(source).as_posix()
                    if verified.is_file()
                    else "archived phase replay verification",
                    "use": (
                        "Compare independent screens; do not assign a shared world to the population."
                        if kind == "variable_neat"
                        else "Activation maps do not establish object recognition."
                        if kind == "pixel_cnn"
                        else "Identify the clip and its archived episode outcome."
                    ),
                }
            )
    base = source / "phase1-eval/representatives"
    for key, original in read(base / "index.json").items():
        path = base / f"{key}.jsonl"
        if not path.is_file():
            continue
        started, ending = header(path), footer(path)
        spec = original.get("agent") if isinstance(original, dict) else None
        name = (
            spec["id"] if isinstance(spec, dict) else "random" if key == "random_failure" else None
        )
        if name is None:
            continue
        record = next(
            row for row in frozen["candidates"] if row["name"] == name and row["role"] == "baseline"
        )
        frames = base / "random_failure_frames" if key == "random_failure" else None
        material.append(
            {
                "model_id": name,
                "model_format": "baseline_rule",
                "model_sha256": record["sha256"],
                "model_path": None,
                "frozen_roles": [record["id"]],
                "stage": key,
                "training_transitions": None,
                "generation": None,
                "episode_score": ending["score"],
                "end_reason": ending["reason"],
                "replay": path.relative_to(source).as_posix(),
                "game_state_log": path.relative_to(source).as_posix()
                if started["snapshots"]
                else None,
                "observation": "27 visible float32 values",
                "trace": None,
                "activation_type": None,
                "fps": started["fps"],
                "frames": frames.relative_to(source).as_posix() if frames else None,
                "saved_png_frames": len(list(frames.glob("*.png"))) if frames else 0,
                "verified_ticks": ending["tick"],
                "proof": "archived Phase 1 representative verification",
                "use": "Label the representative role and observed outcome.",
            }
        )
    registered = [
        {
            **row,
            "matching_existing_replays": [
                item["replay"] for item in material if item["model_sha256"] == row["sha256"]
            ],
        }
        for row in frozen["video_candidates"]
    ]
    return {
        "schema": "phase6-video-assets-v1",
        "path_base": "outputs/",
        "replay_scope": "archived public development or validation replay; final holdout rows use course IDs only",
        "registered_candidates": registered,
        "assets": material,
    }
