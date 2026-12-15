"""Read-only audit of the Phase 6 freeze, historical checkpoints and media."""

import argparse
from collections import Counter
from pathlib import Path

from phase4_1_train import prior_snapshot
from phase6_archive import archive_inventory
from phase6_materials import footer, header

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

BASE = "2e81b99fe8b33f5c477d03004811e3113814a7ff"
SOURCE = Path("docs/results/phase6")
FREEZE = "f70080af8619f693bad72a49dcc565983b02ab5f6f06f4d8541323d7f91ee36d"
COUNTS = {"fixed_mlp": 98, "fixed_ga": 36, "variable_neat": 56, "pixel_cnn": 17, "baseline_rule": 1}


def frozen_source():
    if (
        digest_file(SOURCE / "frozen.json") != FREEZE
        or read(SOURCE / "freeze-receipt.json")["sha256"] != FREEZE
    ):
        raise ValueError("Phase 6 freeze hash differs")
    return {p.name: digest_file(p) for p in sorted(SOURCE.iterdir()) if p.is_file()}


def media(root):
    assets = read(SOURCE / "video-assets.json")
    if Counter(r["model_format"] for r in assets["assets"]) != COUNTS:
        raise ValueError("Phase 6 media inventory count differs")
    checked = []
    models = {}
    for asset in assets["assets"]:
        issues = []
        base = root.parent
        if artifact := asset["model_path"]:
            if artifact not in models:
                file = base / artifact
                models[artifact] = digest_file(file) if file.is_file() else None
            if models[artifact] != asset["model_sha256"]:
                issues.append("missing or mismatched source model")
        replay = base / asset["replay"]
        if replay.is_file():
            end = footer(replay)
            if (end["tick"], end["score"], end["reason"], header(replay)["fps"]) != (
                asset["verified_ticks"],
                asset["episode_score"],
                asset["end_reason"],
                60,
            ):
                issues.append("replay footer or rate differs")
            if asset["game_state_log"] and not header(replay)["snapshots"]:
                issues.append("game state log lacks snapshots")
        else:
            issues.append("missing replay")
        if filename := asset["trace"]:
            trace = base / filename
            if trace.is_file():
                row = header(trace)
                observed = (
                    row.get("weights_sha256", row.get("model_sha256")),
                    row.get("checkpoint_step"),
                    row.get("generation"),
                )
                if observed != (
                    asset["model_sha256"],
                    asset["training_transitions"],
                    asset["generation"],
                ):
                    issues.append("trace model, saved step or generation differs")
            else:
                issues.append("missing NN trace")
        if asset["frames"]:
            frames = list((base / asset["frames"]).glob("*.png"))
            if len(frames) != asset["saved_png_frames"]:
                issues.append("PNG count differs")
        checked.append(
            {
                **asset,
                "issues": issues,
                "needs_png_for_render": asset["frames"] is None,
                "replay_sha256": digest_file(replay) if replay.is_file() else None,
            }
        )
    return {
        "counts": COUNTS,
        "missing_registered_replay": [
            x["name"] for x in assets["registered_candidates"] if not x["matching_existing_replays"]
        ],
        "asset_count": len(checked),
        "distinct_files_hashed": len(models),
        "issue_count": sum(bool(r["issues"]) for r in checked),
        "assets": checked,
    }


def audit(root, before):
    folder = root / "manifests"
    snapshot = folder / "archive-before.json"
    freeze = frozen_source()
    if before and not snapshot.exists():
        save_json(snapshot, prior_snapshot(root))
    inventory = archive_inventory(root)
    files = read(snapshot)
    if prior_snapshot(root) != files:
        raise ValueError("historical output paths, sizes or timestamps changed")
    result = {
        "checkpoint_count": len(inventory),
        "historical_files": len(files),
        "historical_bytes": sum(p[0] for p in files.values()),
        "phase6_public_sha256": freeze,
        "snapshot_sha256": digest_file(snapshot),
    }
    if before:
        assets = media(root)
        save_json(folder / "archive-media.json", assets)
        save_json(folder / "preflight.json", result)
    else:
        if result != read(folder / "preflight.json"):
            raise ValueError("historical audit differs from preflight")
        save_json(folder / "archive-after.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before", "after"))
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    args = parser.parse_args()
    audit(args.root, args.phase == "before")
