"""Seal the previous documentary, reviewed prototypes and frozen research."""

import argparse
from pathlib import Path
from shutil import copyfile

from phase8_1_impact_review import preserve
from phase8_audit import audit as research_audit

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

BASE = "38256530942886aa68c5944b8a23a91bd523f59e"
ROOT = Path("outputs/phase8-2")
ENDURANCE = "chrome-dino-ai-endurance"


def prior_delivery(root):
    old = root.parent
    review = old / "phase8-1/impact-review"
    info = read(review / "verification/review.json")
    approved = read(Path("docs/results/phase8-1/impact-review.json"))
    impacts = {}
    for name, row in info["movies"].items():
        expected = approved["movies"][name]["sha256"]
        if digest_file(review / "renders" / f"{name}.mp4") != expected or row["sha256"] != expected:
            raise ValueError("approved impact revision differs from the archived cut")
        impacts[name] = expected
    return {
        "phase8": preserve(old / "phase8"),
        "phase8-1": preserve(old / "phase8-1"),
        "impact": impacts,
    }


def audit(root, final=False):
    summary = research_audit(root, final=final, hash_initial=not final)
    earlier = prior_delivery(root)
    receipt = root / "manifests/approved-before.json"
    if receipt.exists() and read(receipt) != earlier:
        raise ValueError("an approved movie or receipt changed")
    if final:
        if not receipt.exists():
            raise ValueError("initial approved inventory is missing")
        save_json(root / "manifests/preservation.json", {**summary, "approved": earlier})
    else:
        save_json(receipt, earlier)
    print("Approved archives verified", earlier, flush=True)
    return {**summary, "approved": earlier}


def endurance(root):
    old = root.parent / "phase8"
    source = old / "renders" / f"{ENDURANCE}.mp4"
    target = root / "renders" / source.name
    receipt = read(Path("docs/results/phase8/videos.json"))[ENDURANCE]
    if digest_file(source) != receipt["sha256"]:
        raise ValueError("the approved endurance master differs")
    if not target.exists():
        # Export the approved MP4 byte-for-byte to the standalone review directory.
        pending = target.with_suffix(".pending")
        copyfile(source, pending)
        if digest_file(pending) != receipt["sha256"]:
            raise ValueError("endurance copy failed its SHA-256 check")
        pending.rename(target)
    if digest_file(target) != receipt["sha256"]:
        raise ValueError("the endurance export is not bit-identical")
    save_json(root / "verification" / f"{ENDURANCE}.json", {**receipt, "reused_phase8": True})
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    audit(args.root, final=args.stage == "after")
    endurance(args.root)
