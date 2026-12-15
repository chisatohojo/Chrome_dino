"""Record project preservation against the frozen Phase 6 and Phase 7 receipts."""

import argparse
from pathlib import Path

from phase4_1_train import prior_snapshot
from phase6_archive import archive_inventory
from phase7_audit import frozen_source

from chrome_dino.cinema import source_path
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.final_evaluation import fingerprint
from chrome_dino.genetic_training import read

BASE = "1a461036c6c1da1c3821714c1d5f58b056c299a0"


def checkpoint_receipt(root):
    archive = archive_inventory(root)
    return {
        "checkpoints_hashed": len(archive),
        "checkpoint_bytes": sum(row["bytes"] for row in archive),
        "checkpoint_index_sha256": fingerprint(archive),
    }


def audit(root, final, hash_initial=False):
    folder = root / "manifests"
    snapshot_file = folder / "archive-snapshot.json"
    snapshot = prior_snapshot(root)
    if not snapshot_file.exists():
        if final:
            raise ValueError("Phase 8 initial archive snapshot is missing")
        save_json(snapshot_file, snapshot)
    baseline = read(snapshot_file)
    if snapshot != baseline:
        raise ValueError("an earlier Phase output was added, removed or modified")

    phase7 = root.parent / "phase7"
    receipts = phase7 / "manifests/artifact-inventory.json"
    previous_assets = read(receipts)["files"]
    for item in previous_assets:
        path = source_path(phase7, item["file"])
        if path.stat().st_size != item["bytes"] or digest_file(path) != item["sha256"]:
            raise ValueError(f"Phase 7 artifact differs: {item['file']}")
    summary = {
        "historical_files": len(baseline),
        "historical_bytes": sum(item[0] for item in baseline.values()),
        "historical_paths_sizes_mtimes_sha256": digest_file(snapshot_file),
        "phase6_public_sha256": frozen_source(),
        "phase7_inventory_sha256": digest_file(receipts),
        "phase7_artifacts_hashed": len(previous_assets),
    }
    preflight = folder / "archive-before.json"
    before_hashes = folder / "checkpoint-before.json"
    if final:
        if summary != read(preflight):
            raise ValueError("final Phase 8 audit differs from the initial audit")
        checked = checkpoint_receipt(root)
        if checked != read(before_hashes):
            raise ValueError("final checkpoint SHA-256 inventory differs from the initial audit")
        summary.update(checked)
        save_json(folder / "archive-after.json", summary)
    elif preflight.is_file():
        if summary != read(preflight):
            raise ValueError("Phase 8 preflight changed")
    else:
        save_json(preflight, summary)
    if hash_initial and not before_hashes.exists():
        checked = checkpoint_receipt(root)
        save_json(before_hashes, checked)
        print(f"Checkpoint SHA-256 verified: {checked['checkpoints_hashed']:,}", flush=True)
    print(
        f"Archive verified: {summary['historical_files']:,} files, {len(previous_assets)} Phase 7 hashes"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before", "after"))
    parser.add_argument(
        "--checksums", action="store_true", help="record the initial checkpoint hashes"
    )
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    args = parser.parse_args()
    audit(args.root, final=args.phase == "after", hash_initial=args.checksums)


if __name__ == "__main__":
    main()
