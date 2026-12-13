"""Finish held-aside evaluation, verification, and reporting after the main GA runs."""

import argparse
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import psutil

from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

BASE = "0180da608d2c453e6f66a0aae49901402264b987"
ORIGIN = "https://github.com/chisatohojo/Chrome_dino.git"
PHASE_FILES = (
    "AGENTS.md",
    "README.md",
    "configs/phase4_0.toml",
    "docs/GENETIC_ALGORITHM.md",
    "docs/PHASE_4_0_REPORT.md",
    "docs/ROADMAP.md",
    "docs/images/phase4-0",
    "docs/results/phase4-0",
    "scripts/phase4_0_audit.py",
    "scripts/phase4_0_eval.py",
    "scripts/phase4_0_finish.py",
    "scripts/phase4_0_history.py",
    "scripts/phase4_0_report.py",
    "scripts/phase4_0_train.py",
    "src/chrome_dino/ddqn_diagnostics.py",
    "src/chrome_dino/dqn_evaluation.py",
    "src/chrome_dino/genetic.py",
    "src/chrome_dino/genetic_training.py",
    "tests/test_genetic.py",
)


def verify(root):
    environment = {
        **os.environ,
        "CHROME_DINO_TEST": "1",
        "CHROMIUM_REFERENCE_DIR": "outputs/phase0-1/chromium",
        "PYTHONUTF8": "1",
    }
    commands = (
        ("pytest", ("pytest", "-q")),
        ("ruff", ("ruff", "check", ".")),
        ("format", ("ruff", "format", "--check", ".")),
        ("dependencies", ("pip", "check")),
    )
    results = {}
    for name, args in commands:
        print(f"Running {name}", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", *args],
            env=environment,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        print(result.stdout, end="", flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} failed with exit code {result.returncode}")
        results[name] = result.stdout.strip().splitlines()[-1]
    if not re.fullmatch(r"\d+ passed(?:, \d+ warnings?)? in [0-9.]+s.*", results["pytest"]):
        raise RuntimeError("official pytest must pass with no skipped tests")
    results["machine"] = {
        "os": platform.system(),
        "cpu": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_gib": round(psutil.virtual_memory().total / 1024**3, 2),
    }
    save_json(root / "verification.json", results)
    return results


def publish(
    root,
    *,
    base=BASE,
    phase_files=PHASE_FILES,
    message="Run fixed-topology genetic evolution experiment",
):
    def git(*args):
        return subprocess.check_output(["git", *args], encoding="utf-8")

    def remote_revision():
        return git("ls-remote", "origin", "refs/heads/main").split()[0]

    if (
        git("branch", "--show-current").strip() != "main"
        or git("remote", "get-url", "origin").strip() != ORIGIN
    ):
        raise ValueError("publish to the original main and origin")
    if git("rev-parse", "HEAD").strip() != base or remote_revision() != base:
        raise ValueError("main has moved since the beginning of this experiment")
    status = git("status", "--porcelain=v1", "-z", "--untracked-files=all")
    changes = [entry for entry in status.split("\0") if entry]
    if any(entry[0] not in " ?" for entry in changes):
        raise ValueError("pre-existing staged changes require review")
    if any(
        not any(entry[3:] == path or entry[3:].startswith(path + "/") for path in phase_files)
        for entry in changes
    ):
        raise ValueError("unrelated working tree changes require review")
    subprocess.run(["git", "diff", "--check"], check=True)
    subprocess.run(["git", "add", "--", *phase_files], check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    subprocess.run(["git", "commit", "-m", message], check=True)
    subprocess.run(["git", "push", "origin", "main"], check=True)
    local = git("rev-parse", "HEAD").strip()
    remote = remote_revision()
    if local != remote or git("status", "--porcelain"):
        raise ValueError("published revision or clean working tree could not be verified")
    save_json(root / "publication.json", {"commit": local, "remote_main": remote, "clean": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-0"))
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--eval-workers", choices=(1, 2, 4), type=int, default=1)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.after_pid:
        try:
            process = psutil.Process(args.after_pid)
            print(f"Waiting for local training process {process.pid}", flush=True)
            process.wait()
        except psutil.NoSuchProcess:
            pass
    if read(root / "trained.json")["total_transitions"] != 6_000_000:
        raise ValueError("the main budgets are incomplete")
    for name, command_args in (
        ("eval", ["--workers", str(args.eval_workers)]),
        ("audit", ["verify"]),
    ):
        subprocess.run(
            [
                sys.executable,
                "-u",
                f"scripts/phase4_0_{name}.py",
                "--root",
                str(root),
                *command_args,
            ],
            check=True,
        )
    verify(root)
    subprocess.run(
        [sys.executable, "-u", "scripts/phase4_0_report.py", "--root", str(root)],
        check=True,
    )
    if args.publish:
        publish(root)


if __name__ == "__main__":
    main()
