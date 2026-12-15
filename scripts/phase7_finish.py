"""Finish the complete Phase 7 package after the active endurance render."""

import argparse
import subprocess
import sys
from pathlib import Path

import psutil
from phase4_0_finish import publish, verify
from phase7_audit import BASE, audit
from phase7_render import NAMES

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

FILES = (
    "AGENTS.md",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "configs/cinema",
    "docs/CINEMA_ARCHITECTURE.md",
    "docs/CINEMA_STYLE_GUIDE.md",
    "docs/VIDEO_PRODUCTION.md",
    "docs/PHASE_7_REPORT.md",
    "docs/ROADMAP.md",
    "docs/results/phase7",
    "scripts/phase7_audit.py",
    "scripts/phase7_capture.py",
    "scripts/phase7_finish.py",
    "scripts/phase7_media_player.ps1",
    "scripts/phase7_playback.py",
    "scripts/phase7_render.py",
    "scripts/phase7_report.py",
    "src/chrome_dino/cinema.py",
    "src/chrome_dino/cinema_codec.py",
    "src/chrome_dino/cinema_media.py",
    "src/chrome_dino/cinema_studio.py",
    "src/chrome_dino/cinema_visuals.py",
    "tests/test_cinema.py",
)


def run(stage, root, *args):
    subprocess.run(
        [sys.executable, "-u", f"scripts/phase7_{stage}.py", *args, "--root", str(root)],
        check=True,
    )


def inventory(root):
    areas = ("renders", "timeline", "audio", "previews", "manifests", "verification", "reports")
    paths = [
        path
        for area in areas
        for path in (root / area).iterdir()
        if path.is_file() and path.name not in ("experiment.lock", "artifact-inventory.json")
    ]
    paths.extend(
        p
        for p in (root / "index.html", root / "publication.json", root / "verification.json")
        if p.is_file()
    )
    items = [
        {
            "file": p.relative_to(root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": digest_file(p),
        }
        for p in sorted(paths)
    ]
    save_json(
        root / "manifests/artifact-inventory.json",
        {"files": items, "bytes": sum(item["bytes"] for item in items)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    parser.add_argument("--after-pid", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.after_pid:
        try:
            print(f"Waiting for the Phase 7 rendering process {args.after_pid}", flush=True)
            psutil.Process(args.after_pid).wait()
        except psutil.NoSuchProcess:
            pass
    for name in NAMES:
        output = root / "renders" / f"{name}.mp4"
        receipt = root / "verification" / f"{name}.json"
        if not output.exists():
            run("render", root, "render", "--movie", name)
        if digest_file(output) != read(receipt)["sha256"]:
            raise ValueError(f"published clip differs from its render receipt: {name}")
    if args.render_only:
        return
    run("playback", root, "--endurance")
    if not (root / "manifests/archive-after.json").exists():
        audit(root, before=False)
    if not (root / "verification.json").exists():
        verify(root)
    run("report", root)
    if args.publish:
        publish(
            root,
            base=BASE,
            phase_files=FILES,
            message="Build and verify the Chrome Dino Cinema production pipeline",
        )
    inventory(root)


if __name__ == "__main__":
    main()
