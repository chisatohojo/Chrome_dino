"""Verify all prior checkpoints and inventory NEAT artifacts."""

import argparse
from pathlib import Path

import torch
from phase4_1_train import ARCHIVES, prior_snapshot

from chrome_dino.dqn_training import digest_file, digest_state
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read
from chrome_dino.neat_training import load_model


def preservation(root, docs):
    counts = {}
    for phase in (*ARCHIVES, "phase4-0"):
        inventory = read(docs / phase / "checkpoints.json")
        rows = (
            inventory
            if isinstance(inventory, list)
            else [row for entries in inventory.values() for row in entries]
        )
        for row in rows:
            relative = row.get("file", row.get("path"))
            path = root.parent / phase / relative
            if path.stat().st_size != row["bytes"] or digest_file(path) != row["sha256"]:
                raise ValueError(f"prior checkpoint changed: {phase}/{relative}")
        counts[phase] = len(rows)
    if sum(counts.values()) != 1605:
        raise ValueError("archive inventory does not cover 1,605 Phase 0–4.0 checkpoints")
    before, after = read(root / "archive-before.json"), prior_snapshot(root)
    if before != after:
        keys = sorted(
            name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
        )
        raise ValueError(f"previous phase outputs changed: {keys[:12]}")
    return {"files": len(before), "checkpoints": counts, "total_checkpoints": sum(counts.values())}


def inventory(root):
    rows = []
    innovation_edges = {}
    for path in sorted(root.rglob("*.pt")):
        state = torch.load(path, weights_only=True, map_location="cpu")
        manifest = state["manifest"]
        record = state["neat_population"]
        proof = read(path.parent.parent / "receipts" / f"{path.stem}.json")
        sha = digest_file(path)
        if proof["sha256"] != sha or proof["step"] != state["step"]:
            raise ValueError(f"NEAT checkpoint receipt differs: {path.name}")
        members = [uid for group in record["species"].values() for uid in group["members"]]
        if set(members) != set(record["genomes"]) or len(set(members)) != len(members):
            raise ValueError(f"NEAT checkpoint species membership is invalid: {path.name}")
        edges = innovation_edges.setdefault(path.parent.parent, {})
        for genome in record["genomes"].values():
            for edge in genome["graph"]["connections"]:
                endpoints = edge["source"], edge["target"]
                if edges.setdefault(edge["innovation"], endpoints) != endpoints:
                    raise ValueError("NEAT innovation counter reused an ID for different endpoints")
        rows.append(
            {
                "file": path.relative_to(root).as_posix(),
                "kind": "complete_checkpoint",
                "sha256": sha,
                "bytes": path.stat().st_size,
                "generation": state["generation"],
                "step": state["step"],
                "species_ids": sorted(record["species"]),
                "individual": None,
                "experiment": manifest["experiment"],
                "settings": manifest["experiment_config"],
                "neat_config_sha256": manifest["neat_config_sha256"],
            }
        )
    for path in sorted(root.rglob("weights/*.json")):
        _, state = load_model(path)
        manifest = state["manifest"]
        rows.append(
            {
                "file": path.relative_to(root).as_posix(),
                "kind": "inference_model",
                "sha256": digest_file(path),
                "bytes": path.stat().st_size,
                "generation": state["generation"],
                "step": state["step"],
                "species_ids": [state["individual"]["species"]],
                "individual": state["individual"]["id"],
                "experiment": manifest["experiment"],
                "settings": manifest["experiment_config"],
                "neat_config_sha256": manifest["neat_config_sha256"],
                "genome_sha256": state["individual"]["sha256"],
            }
        )
    return rows


def parallel_benchmark(root):
    digests = []
    for trial in sorted((root / "benchmark").iterdir()):
        history = [read(path) for path in sorted((trial / "generations").glob("*.json"))]
        digests.append(digest_state(history))
    if len(digests) != 9 or len(set(digests)) != 1:
        raise ValueError("NEAT benchmark native generation records differed with worker count")
    return {"matches": len(digests), "sha256": digests[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-1"))
    parser.add_argument("--docs", type=Path, default=Path("docs/results"))
    args = parser.parse_args()
    preserved = preservation(args.root, args.docs)
    rows = inventory(args.root)
    save_json(args.root / "checkpoint-inventory.json", rows)
    save_json(
        args.root / "audit.json",
        {
            "prior": preserved,
            "new_artifacts": len(rows),
            "new_bytes": sum(row["bytes"] for row in rows),
            "parallel_benchmark": parallel_benchmark(args.root),
        },
    )


if __name__ == "__main__":
    main()
