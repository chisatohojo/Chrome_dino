"""Read-only legacy SHA-256 audit and the Phase 5 checkpoint inventory."""

import argparse
from pathlib import Path

import torch
from phase4_1_train import ARCHIVES, prior_snapshot

from chrome_dino.cnn import ARCHITECTURE
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read


def audit(root, docs):
    prior = {}
    for phase in (*ARCHIVES, "phase4-0", "phase4-1"):
        manifest = read(docs / phase / "checkpoints.json")
        rows = (
            manifest
            if isinstance(manifest, list)
            else [row for group in manifest.values() for row in group]
        )
        for row in rows:
            filename = row.get("file", row.get("path"))
            path = root.parent / phase / filename
            if path.stat().st_size != row["bytes"] or digest_file(path) != row["sha256"]:
                raise ValueError(f"archived checkpoint differs: {phase}/{filename}")
        prior[phase] = len(rows)
    before = read(root / "archive-before.json")
    if sum(prior.values()) != 2601 or prior_snapshot(root) != before:
        raise ValueError("legacy artifacts differ from the experiment start")

    new = []
    for path in sorted(root.rglob("*.pt")):
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        sha = digest_file(path)
        if state["manifest"]["architecture"] != ARCHITECTURE:
            raise ValueError("unexpected phase checkpoint type")
        if path.parent.name == "full":
            receipt = read(path.parent.parent / "receipts" / f"{path.stem}.json")
            if receipt["sha256"] != sha or receipt["step"] != state["step"]:
                raise ValueError("new checkpoint differs from its save receipt")
            replay = state["replay"]
            if replay["total"] != state["step"] or replay["frames"].dtype != torch.uint8:
                raise ValueError("checkpoint frame ring does not match the game step")
            saved_frames = len(replay["frames"]) + len(replay["extra"])
        else:
            saved_frames = None
        new.append(
            {
                "file": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha,
                "step": state["step"],
                "updates": state["updates"],
                "run": state["manifest"]["experiment"],
                "architecture": ARCHITECTURE,
                "saved_frames": saved_frames,
            }
        )
    digest_rows = {
        "previous": prior,
        "previous_count": sum(prior.values()),
        "previous_files": len(before),
        "new_count": len(new),
        "new_bytes": sum(row["bytes"] for row in new),
    }
    return digest_rows, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--docs", type=Path, default=Path("docs/results"))
    args = parser.parse_args()
    result, files = audit(args.root, args.docs)
    save_json(args.root / "checkpoint-inventory.json", files)
    save_json(args.root / "audit.json", result)


if __name__ == "__main__":
    main()
