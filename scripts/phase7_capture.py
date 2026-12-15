"""Materialize verified native Chrome footage while preserving prior research."""

import argparse
import hashlib
import json
import os
import sqlite3
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from phase3_2_train import session
from phase5_train import configure
from phase6_materials import header
from phase7_audit import FREEZE, SOURCE, frozen_source

from chrome_dino import neat_replay
from chrome_dino.agents import AGENTS
from chrome_dino.chromium_replay import record_episode, verify_replay
from chrome_dino.cinema_media import Media
from chrome_dino.controls import ACTION_KEYS
from chrome_dino.dqn_evaluation import load_weights, record_network, verify_network
from chrome_dino.dqn_training import digest_file, write_event
from chrome_dino.evaluation import locked_env, save_json
from chrome_dino.evaluation_seeds import derive, phase1_seeds, prepare_vault
from chrome_dino.genetic_training import read

SPECIAL = {
    "ga-first": "phase4-0/growth/GA-C/gen-00000/00019/replay.jsonl",
    "ga-peer": "phase4-0/growth/GA-C/gen-00000/00031/replay.jsonl",
    "ga-peer-late": "phase4-0/growth/GA-C/gen-00094/02950/replay.jsonl",
    "neat-before": "phase4-1/growth/NEAT-B/gen-00043/01209/replay.jsonl",
    "neat-after": "phase4-1/growth/NEAT-B/gen-00044/01242/replay.jsonl",
    "neat-species": "phase4-1/growth/NEAT-C/gen-00005/00178/replay.jsonl",
    "cnn-e-initial": "phase5/growth/CNN-E/0000000/replay.jsonl",
    "dqn-initial": "phase2/growth/DQN-C/0000000/replay.jsonl",
    "hddqn-hold": "phase3-1/growth/HDDQN-D-exploration/replay.jsonl",
}


def holdout_episode(root):
    frozen_source()
    frozen = read(SOURCE / "frozen.json")
    item = next(r for r in frozen["candidates"] if r["id"] == "PER-D/1000000/end")
    file = root.parent / "phase6/episodes.sqlite3"
    with sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT digest FROM freeze").fetchone() != (FREEZE,):
            raise ValueError("final evaluation ledger belongs to another experiment")
        matching = db.execute(
            "SELECT course, data FROM episodes WHERE policy=? "
            "AND json_extract(data, '$.score')=5238 "
            "AND json_extract(data, '$.steps')=18000 "
            "AND json_extract(data, '$.reason')='step_limit' ORDER BY course LIMIT 1",
            (item["policy"],),
        ).fetchone()
    if matching is None:
        raise ValueError("no frozen PER-D limit example in the final ledger")
    index, raw = matching
    vault = Path(os.environ["LOCALAPPDATA"]) / "ChromeDinoResearch/phase1-v1-final.json"
    if (
        not vault.is_file()
        or prepare_vault(vault)["final_commitment"] != frozen["final_panel_commitment"]
    ):
        raise ValueError("private final seed vault cannot be validated")
    row = json.loads(raw)
    if sha256(bytes(int(a) for a in row["actions"])).hexdigest() != row["action_sha256"]:
        raise ValueError("recorded final evaluation actions fail their checksum")
    return item, read(vault)["final"][index], row


def native_capture(path, seed, infer, *, expected=None, weights_sha=None):
    if (path / "verified.json").exists():
        result = read(path / "verified.json")
        if result["model_sha256"] != weights_sha or (
            expected and result["course"] != expected["course"]
        ):
            raise ValueError("cached native footage provenance differs")
        return result
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{path.name}-incomplete-", dir=path.parent))
    (staging / "png").mkdir()
    trajectory = staging / "replay.jsonl"
    trace = staging / "nn.jsonl"
    actions = bytearray()
    with locked_env() as env:
        obs, _ = env.reset(seed=seed)
        save_json(staging / "initial.json", env.state)
        with (
            record_episode(trajectory, env, snapshots=True) as step,
            trace.open("x", encoding="utf-8") as log,
        ):
            write_event(log, {"kind": "header", "weights_sha256": weights_sha, "epsilon": 0})
            while True:
                tick = env.state["tick"]
                (staging / "png" / f"frame_{tick:08d}.png").write_bytes(env.png())
                row = infer(obs, tick)
                act = int(row["action"])
                if expected and (
                    tick >= len(expected["actions"]) or act != int(expected["actions"][tick])
                ):
                    raise ValueError(f"frozen PER-D greedy action differs at tick {tick}")
                actions.append(act)
                obs, reward, term, trunc, _ = step(ACTION_KEYS[act])
                write_event(
                    log,
                    {
                        "kind": "frame",
                        "frame": tick,
                        "next_frame": tick + 1,
                        "reward": reward,
                        **row,
                    },
                )
                if term or trunc:
                    (staging / "png" / f"frame_{env.state['tick']:08d}.png").write_bytes(env.png())
                    break
    end = verify_replay(trajectory)
    digest = hashlib.sha256(actions).hexdigest()
    if expected and (
        (end["score"], end["tick"], end["reason"], end["reward"], digest)
        != (
            expected["score"],
            expected["steps"],
            expected["reason"],
            expected["reward"],
            expected["action_sha256"],
        )
    ):
        raise ValueError("playback score, duration, outcome, reward or inputs differ from Phase 6")
    evidence = {
        **end,
        "model_sha256": weights_sha,
        "action_sha256": digest,
        "frames": end["tick"] + 1,
        "course": expected["course"] if expected else None,
    }
    save_json(staging / "verified.json", evidence)
    staging.rename(path)
    return evidence


def capture_limit(root):
    candidate, seed, expected = holdout_episode(root)
    weights = root.parent / candidate["path"]
    if digest_file(weights) != candidate["sha256"]:
        raise ValueError("PER-D model digest differs from Phase 6")
    model, _ = load_weights(weights)
    width = candidate["inference"]["workers"]

    @torch.inference_mode()
    def infer(obs, _):
        batch = torch.from_numpy(np.repeat(obs[None], width, axis=0))
        first, second, values = [layer[0].tolist() for layer in model.activations(batch)]
        action = int(np.argmax(values))
        return {
            "observation": obs.tolist(),
            "hidden1": first,
            "hidden2": second,
            "q": values,
            "action": action,
            "greedy": action,
            "source": "greedy",
            "hold_remaining": 0,
        }

    return native_capture(
        root / "replays/per-d-limit",
        seed,
        infer,
        expected=expected,
        weights_sha=candidate["sha256"],
    )


def copy_initial(replay, destination):
    meta = header(replay)
    with locked_env() as env:
        env.reset(seed=meta["seed"])
        if env.backend.identity != meta["browser"]:
            raise ValueError("source replay browser differs")
        save_json(destination, env.state)


def check_png(directory, final_tick):
    names = sorted(file.stem for file in directory.glob("frame_*.png"))
    if names != [f"frame_{tick:08d}" for tick in range(final_tick + 1)]:
        raise ValueError("native PNG sequence is incomplete")


def archived(root, label, row, *, role=None, budget=None):
    base = root.parent
    out = root / "assets" / label
    evidence = out / "material.json"
    if evidence.is_file():
        return read(evidence)
    out.mkdir(parents=True, exist_ok=True)
    replay = base / row["replay"]
    weights = base / row["model_path"]
    if digest_file(weights) != row["model_sha256"]:
        raise ValueError(f"source model hash differs: {label}")
    if row["model_format"] == "variable_neat":
        neat_replay.verify(replay.parent, weights)
    elif row["model_format"] != "pixel_cnn":
        verify_network(replay.parent, weights)
    frames = base / row["frames"] if row["frames"] else out / "png"
    end = verify_replay(replay, frames=frames if not frames.exists() else None)
    check_png(frames, end["tick"])
    copy_initial(replay, out / "initial.json")
    result = {
        **row,
        "id": label,
        "source": "archived replay",
        "budget": budget,
        "role": role,
        "frames": frames.relative_to(base).as_posix(),
        "initial": (out / "initial.json").relative_to(base).as_posix(),
        "saved_png_frames": end["tick"] + 1,
        "trajectory_sha256": end["trajectory_sha256"],
    }
    if row["model_format"] == "pixel_cnn":
        image_source = Media(base, result)
        night = None
        for tick in range(end["tick"] + 1):
            image_source.cnn(tick)
            if night is None and image_source.state(tick)["night"]:
                night = tick
        result.update(first_night_tick=night, checked_png_activation_ticks=end["tick"])
    save_json(evidence, result)
    print(label, end["score"], end["tick"], end["reason"], flush=True)
    return result


def new_row(root, label, candidate, directory, end, kind):
    base = root.parent
    return {
        "id": label,
        "source": "Phase 7 verified replay",
        "model_id": candidate["name"],
        "model_format": kind,
        "model_path": candidate["path"],
        "model_sha256": candidate["sha256"],
        "training_transitions": candidate["step"],
        "generation": candidate["generation"],
        "budget": candidate["budget"],
        "role": candidate["role"],
        "episode_score": end["score"],
        "end_reason": end["reason"],
        "verified_ticks": end["tick"],
        "trajectory_sha256": end["trajectory_sha256"],
        "saved_png_frames": end["tick"] + 1,
        "replay": (directory / "replay.jsonl").relative_to(base).as_posix(),
        "game_state_log": (directory / "replay.jsonl").relative_to(base).as_posix(),
        "trace": (directory / "nn.jsonl").relative_to(base).as_posix(),
        "frames": (directory / "png").relative_to(base).as_posix(),
        "initial": (directory / "initial.json").relative_to(base).as_posix(),
        "course": end.get("course"),
        "fps": 60,
    }


def new_network(root, label, candidate):
    directory = root / "replays" / label
    weights = root.parent / candidate["path"]
    if digest_file(weights) != candidate["sha256"]:
        raise ValueError("frozen model differs from Phase 6")
    if not (directory / "verified.json").is_file():
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=f".{label}-incomplete-", dir=directory.parent))
        record_network(staging, weights, phase1_seeds()["development"][0], png=True)
        copy_initial(staging / "replay.jsonl", staging / "initial.json")
        staging.rename(directory)
    proof = read(directory / "verified.json")
    if proof["weights_sha256"] != candidate["sha256"]:
        raise ValueError("cached replay refers to another checkpoint")
    kind = "fixed_ga" if candidate["name"].startswith("GA-") else "fixed_mlp"
    return new_row(root, label, candidate, directory, proof, kind)


def candidate_set():
    return {row["id"]: row for row in read(SOURCE / "frozen.json")["candidates"]}


def rule(root, candidates):
    candidate = candidates["baseline/rule_v2"]
    originals = root.parent / "phase1-eval/validation/episodes/rule_v2"
    rows = sorted(
        (read(path) for path in originals.glob("*.json")), key=lambda r: (r["score"], r["episode"])
    )
    reference = rows[(len(rows) - 1) // 2]
    index = reference["episode"]
    agent = AGENTS["rule_v2"](**candidate["configuration"]["config"])
    agent.reset(derive("agent/validation/rule_v2", index))
    path = root / "replays/rule-v2"
    end = native_capture(
        path,
        phase1_seeds()["validation"][index],
        lambda obs, _: {"action": int(agent.act(obs))},
        weights_sha=candidate["sha256"],
    )
    if (end["tick"], end["score"], end["reason"]) != (
        reference["steps"],
        reference["score"],
        reference["reason"],
    ):
        raise ValueError("Rule v2 representative differs from archived validation")
    return {
        **new_row(root, "rule-v2", candidate, path, end, "baseline_rule"),
        "course": "public-validation-median",
    }


def stage(root):
    source = read(SOURCE / "video-assets.json")
    indexed = {row["replay"]: row for row in source["assets"]}
    candidates = candidate_set()
    work = {}
    for row in source["registered_candidates"]:
        label = row["name"].lower()
        if row["matching_existing_replays"]:
            work[label] = archived(
                root,
                label,
                indexed[row["matching_existing_replays"][0]],
                role=row["role"],
                budget=row["budget"],
            )
        else:
            work[label] = new_network(root, label, candidates[row["id"]])
    for label, path in SPECIAL.items():
        work[label] = archived(root, label, indexed[path])
    work["per-e-end"] = new_network(root, "per-e-end", candidates["PER-E/1000000/end"])
    work["rule-v2"] = rule(root, candidates)
    proof = capture_limit(root)
    work["per-d-limit"] = new_row(
        root,
        "per-d-limit",
        candidates["PER-D/1000000/end"],
        root / "replays/per-d-limit",
        proof,
        "fixed_mlp",
    )
    save_json(
        root / "manifests/materials.json", {"version": 1, "phase6_freeze": FREEZE, "assets": work}
    )
    print("prepared", len(work), "materials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("limit", "all"))
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    args = parser.parse_args()
    configure()
    with session(args.root):
        if args.phase == "limit":
            print(capture_limit(args.root), flush=True)
        else:
            stage(args.root)
