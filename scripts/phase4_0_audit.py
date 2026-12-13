"""Check archived Phase 0–3.3 artifacts and index every Phase 4.0 model."""

import argparse
from pathlib import Path

import torch
from phase4_0_train import ARCHIVES

from chrome_dino.dqn_training import digest_file, digest_state
from chrome_dino.evaluation import save_json
from chrome_dino.genetic import gene_hash, genes_from_weights
from chrome_dino.genetic_training import read

IMPORTANT = ("PER-E/weights/0700000.pt", "PER-F/weights/1000000.pt", "PER-D/weights/1000000.pt")


def archive_tree(sibling):
    paths = [path for path in sibling.iterdir() if path.name != "phase4-0"]
    result = {}
    for path in paths:
        files = path.rglob("*") if path.is_dir() else (path,)
        for item in files:
            if item.is_file():
                entry = item.stat()
                result[item.relative_to(sibling).as_posix()] = [entry.st_size, entry.st_mtime_ns]
    return result


def preservation(root, docs):
    counts = {}
    important = {}
    for phase in ARCHIVES:
        saved = read(docs / phase / "checkpoints.json")
        count = 0
        for files in saved.values():
            for entry in files:
                relative = entry.get("path", entry.get("file"))
                path = root.parent / phase / relative
                if path.stat().st_size != entry["bytes"] or digest_file(path) != entry["sha256"]:
                    raise ValueError(f"prior checkpoint content differs: {phase}/{relative}")
                count += 1
                if phase == "phase3-3" and relative in IMPORTANT:
                    important[relative] = entry["sha256"]
        counts[phase] = count
    if sum(counts.values()) != 546 or set(important) != set(IMPORTANT):
        raise ValueError("prior checkpoint inventory is incomplete")
    before = read(root / "archive-before.json")
    after = archive_tree(root.parent)
    if before != after:
        changes = [
            key for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)
        ]
        raise ValueError(f"prior outputs changed: {changes[:12]}")
    return {
        "checkpoints": counts,
        "total_checkpoints": sum(counts.values()),
        "important_per_checkpoints": important,
        "preserved_output_files": len(after),
    }


def inventory(root):
    rows = []
    for path in sorted(root.rglob("*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        individual = checkpoint.get("individual")
        row = {
            "file": path.relative_to(root).as_posix(),
            "sha256": digest_file(path),
            "bytes": path.stat().st_size,
            "generation": checkpoint["generation"],
            "step": checkpoint["step"],
            "experiment": checkpoint["manifest"]["experiment"],
            "config": checkpoint["manifest"]["ga"],
            "individual": individual,
        }
        if individual is not None:
            if gene_hash(genes_from_weights(checkpoint["online"])) != individual["sha256"]:
                raise ValueError(f"genome integrity failure: {row['file']}")
        else:
            population = checkpoint["population"]
            row["population"] = len(population)
            for metadata, genome in zip(population, checkpoint["genes"].numpy(), strict=True):
                if metadata["sha256"] != gene_hash(genome):
                    raise ValueError(f"population integrity failure: {row['file']}")
        rows.append(row)
    for path in root.glob("*/latest.json"):
        latest = read(path)
        if digest_file(path.parent / latest["path"]) != latest["sha256"]:
            raise ValueError("latest checkpoint differs from the committed hash")
    return rows


def parallel_reference(root):
    owner = root / "benchmark"
    checks = {}
    for trial in sorted(owner.iterdir()):
        rows = [read(p) for p in sorted((trial / "generations").glob("*.json"))]
        checks[trial.name] = digest_state(rows)
    if len(checks) != 9 or len(set(checks.values())) != 1:
        raise ValueError("official Chrome benchmark results differ across worker counts")
    return {"equal_cases": len(checks), "generation_history_sha256": next(iter(checks.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-0"))
    parser.add_argument("--docs", type=Path, default=Path("docs/results"))
    parser.add_argument("command", choices=("snapshot", "verify"))
    args = parser.parse_args()
    snapshot = args.root / "archive-before.json"
    if args.command == "snapshot":
        if not snapshot.exists():
            save_json(snapshot, archive_tree(args.root.parent))
        return
    saved = preservation(args.root, args.docs)
    rows = inventory(args.root)
    save_json(
        args.root / "audit.json",
        {
            "prior": saved,
            "parallel_reference": parallel_reference(args.root),
            "new_models": len(rows),
            "new_bytes": sum(row["bytes"] for row in rows),
        },
    )
    save_json(args.root / "checkpoint-inventory.json", rows)


if __name__ == "__main__":
    main()
