"""Finish analysis, archive verification, tests and publication after the holdout."""

import argparse
import subprocess
import sys
from pathlib import Path

import psutil
from phase3_2_train import session
from phase4_0_finish import publish, verify
from phase6_archive import BASE, audit
from phase6_run import check_freeze

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

FILES = (
    ".gitattributes",
    "README.md",
    "AGENTS.md",
    "docs/ROADMAP.md",
    "docs/FINAL_EVALUATION_PROTOCOL.md",
    "docs/PHASE_6_REPORT.md",
    "docs/RESEARCH_SUMMARY.md",
    "docs/results/phase6",
    "docs/images/phase6",
    "src/chrome_dino/final_evaluation.py",
    "scripts/phase6_archive.py",
    "scripts/phase6_run.py",
    "scripts/phase6_collect.py",
    "scripts/phase6_figures.py",
    "scripts/phase6_report.py",
    "scripts/phase6_materials.py",
    "scripts/phase6_finish.py",
    "tests/test_final_evaluation.py",
)


def inventory(root):
    file = root / "artifact-inventory.json"
    paths = [
        (path, f"outputs/phase6/{path.relative_to(root).as_posix()}")
        for path in root.rglob("*")
        if path.is_file() and path != file
    ]
    for name in FILES:
        path = Path(name)
        paths.extend(
            (file, file.as_posix())
            for file in (path.rglob("*") if path.is_dir() else [path])
            if file.is_file()
        )
    rows = [
        {"path": relative, "bytes": path.stat().st_size, "sha256": digest_file(path)}
        for path, relative in sorted(paths, key=lambda item: item[1])
    ]
    save_json(
        file,
        {
            "freeze_sha256": digest_file(root / "frozen.json"),
            "verification_sha256": digest_file(root / "verification.json"),
            "files": rows,
            "total_bytes": sum(r["bytes"] for r in rows),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.inventory:
        inventory(root)
        return
    if args.after_pid:
        try:
            print(f"Waiting for the Phase 6 evaluation process {args.after_pid}", flush=True)
            psutil.Process(args.after_pid).wait()
        except psutil.NoSuchProcess:
            pass
    with session(root):
        if (root / "publication.json").is_file():
            if args.publish:
                raise ValueError("Phase 6 has already been published")
            return
        frozen = check_freeze(root)
        evaluated = read(root / "evaluated.json")
        if evaluated["episodes"] != frozen["estimate"]["episodes"]:
            raise ValueError("the original Phase 6 holdout schedule is incomplete")
        path = root / "archive-after.json"
        if not path.is_file():
            save_json(path, audit(root, preflight=False))
        if not (root / "verification.json").is_file():
            verify(root)
        subprocess.run(
            [sys.executable, "-u", "scripts/phase6_report.py", "--root", str(root)], check=True
        )
        if args.publish:
            publish(
                root,
                base=BASE,
                phase_files=FILES,
                message="Freeze and evaluate all Chrome Dino research policies",
            )
    if args.publish:
        inventory(root)


if __name__ == "__main__":
    main()
