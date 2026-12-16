"""Preserve the approved research and Phase 8 documentary during prototype production."""

import argparse
from pathlib import Path

from phase8_audit import audit as archive_audit

from chrome_dino.cinema import source_path
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

BASE = "6adcffe2045b924f1a796b93d2dc1e9ac36ed096"
ROOT = Path("outputs/phase8-1")


def audit(root, final=False):
    result = archive_audit(root, final=final, hash_initial=not final)
    approved = root.parent / "phase8"
    delivery = approved / "manifests/delivery.json"
    entry = read(delivery)
    for row in entry["files"]:
        path = source_path(approved, row["file"])
        if path.stat().st_size != row["bytes"] or digest_file(path) != row["sha256"]:
            raise ValueError(f"approved Phase 8 delivery differs: {row['file']}")
    details = {"files": len(entry["files"]), "sha256": digest_file(delivery)}
    receipt = root / "manifests/phase8-preservation.json"
    if final:
        if read(receipt) != details:
            raise ValueError("Phase 8 delivery receipt changed")
        result["phase8_delivery"] = details
        save_json(root / "manifests/preservation.json", result)
    else:
        save_json(receipt, details)
    print(f"Verified {details['files']} approved Phase 8 delivery files", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    audit(args.root, final=args.stage == "after")
