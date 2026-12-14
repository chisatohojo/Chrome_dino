"""Run the paired image-only Double DQN experiment and its acceptance stages."""

import argparse
import json
from itertools import chain, count
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import torch
from phase3_2_train import session
from phase3_eval import load
from phase3_train import resource_samples
from phase4_0_train import ARCHIVES, resources
from phase4_1_train import prior_snapshot
from phase5_stage import benchmark, check_native
from plot_phase2 import events

from chrome_dino.chromium_browser import chrome_seed
from chrome_dino.cnn_training import PixelTraining, numeric_warmup
from chrome_dino.discount_experiment import confirm_warmup
from chrome_dino.dqn import DQNConfig
from chrome_dino.dqn_training import digest_file, train
from chrome_dino.evaluation import save_json
from chrome_dino.evaluation_seeds import check_distinct, derive, phase1_seeds, prepare_vault
from chrome_dino.genetic_training import read

RUNS = tuple(f"CNN-{key}" for key in "DEF")


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def prepare(root, vault):
    if vault is None or not vault.is_file():
        raise ValueError("Phase 1 final evaluation vault is required for exclusion")
    public = prepare_vault(vault)
    prior = {
        phase: read(root.parent / phase / "training-seeds.json")
        for phase in (*ARCHIVES, "phase4-0", "phase4-1")
    }
    if any(data["final_commitment"] != public["final_commitment"] for data in prior.values()):
        raise ValueError("the isolated evaluation vault does not match the archived experiments")
    protected = set(chain(read(vault)["final"], *public["phase1"].values()))
    historical = set(protected)
    for data in prior.values():
        for row in data["runs"].values():
            historical.update(row.get("environment", ()))
            historical.update(chain.from_iterable(row.get("courses", ())))
    used = set(map(chrome_seed, historical))
    baseline = prior["phase3-1"]["runs"]
    runs = {
        name: {
            **baseline[name.replace("CNN-", "HDDQN-")],
            "initialization": derive(f"phase5/{name}/initial", 0),
        }
        for name in RUNS
    }
    check_distinct(chain(protected, *(runs[name]["environment"] for name in RUNS)))
    for name in ("benchmark", "smoke", "pilot"):
        courses = []
        for index in count():
            seed = derive(f"phase5/{name}/environment", index)
            mapped = chrome_seed(seed)
            if mapped not in used:
                used.add(mapped)
                courses.append(seed)
            if len(courses) == 1024:
                break
        runs[name] = {"environment": courses} | {
            key: derive(f"phase5/{name}/{key}", 0)
            for key in ("initialization", "exploration", "hold", "sampling")
        }
    save_json(
        root / "training-seeds.json",
        {
            "final_commitment": public["final_commitment"],
            "protected_count": len(protected),
            "runs": runs,
        },
    )


def latest(path):
    receipts = sorted((path / "receipts").glob("*.json"), reverse=True)
    for candidate in receipts:
        row = read(candidate)
        file = path / row["file"]
        if file.is_file() and digest_file(file) == row["sha256"]:
            return row["step"], file
    return None


def prove_pair(root, name, variant):
    control = root.parent / "phase3-1" / name.replace("CNN", "HDDQN")
    archive = torch.load(
        control / "full/0100000.pt", map_location="cpu", weights_only=True, mmap=True
    )
    proof = confirm_warmup(archive, variant.numeric, 10_000, events(control), events(root / name))
    observed = variant.warm_digest.hexdigest()
    previous = root / name / "warmup-proof.json"
    if previous.is_file():
        if read(previous)["native_state_sha256"] != observed:
            raise ValueError("paired native warm-up no longer matches")
        return
    expected = numeric_warmup(archive["replay"], archive["reserved_seeds"], 2)
    if observed != expected:
        raise ValueError("pixel capture affected a paired native warm-up state")
    save_json(previous, {**proof, "native_state_sha256": observed})


def recover_resources(path, budget, checkpoint):
    target = path / f"resources-{budget:07d}.json"
    if target.is_file():
        return
    replay = checkpoint["replay"]
    frames = replay["frames"]
    scalars = (replay["ids"], *replay["arrays"].values())
    save_json(
        target,
        {
            "seconds_including_final_save": None,
            "checkpoint_elapsed_seconds": checkpoint["seconds"],
            "samples": 0,
            "resources": {},
            "storage": {
                "capacity_frame_bytes": replay["capacity"] * frames[0].nbytes,
                "stored_frame_bytes": frames.nbytes,
                "retained_frames": len(replay["extra"]),
                "retained_bytes": sum(frame.nbytes for frame in replay["extra"].values()),
                "index_and_scalar_bytes": sum(item[0].nbytes for item in scalars)
                * replay["capacity"],
            },
            "cuda_peak_mib": None,
        },
    )


def execute(root, name, budget, config, plan, performance, *, paired=False):
    path = root / name
    target = path / f"complete-{budget:07d}.json"
    if target.is_file():
        result = load(target)
        if not (path / f"resources-{budget:07d}.json").is_file():
            if (progress := latest(path)) is None or progress[0] != budget:
                raise ValueError("completed run has no verified complete checkpoint")
            checkpoint = torch.load(progress[1], weights_only=True, map_location="cpu", mmap=True)
            recover_resources(path, budget, checkpoint)
        return result
    progress = latest(path)
    if progress and progress[0] == budget:
        checkpoint = torch.load(progress[1], weights_only=True, map_location="cpu", mmap=True)
        result = {key: checkpoint[key] for key in ("step", "updates", "seconds", "epsilon")}
        result.update(full=progress[1].name, weights=f"{budget:07d}.pt")
        recover_resources(path, budget, checkpoint)
        save_json(target, result)
        return result
    if progress and progress[0] > budget:
        raise ValueError("checkpoint exceeds requested training budget")
    if disk_usage(root).free < 6 * 1024**3:
        raise OSError("at least 6 GiB is required for the image replay and next checkpoint")
    prior_seconds = (
        torch.load(progress[1], weights_only=True, map_location="cpu", mmap=True)["seconds"]
        if progress
        else 0.0
    )
    case = performance["selected"]
    started = perf_counter()
    with (
        PixelTraining(path, config, plan["sampling"], case["actor"], paired=paired) as variant,
        resource_samples() as samples,
    ):
        result = train(
            path,
            name,
            plan,
            config,
            budget,
            device=case["learner"],
            resume=progress[1] if progress else None,
            telemetry=True,
            warmup_check=(lambda *_: prove_pair(root, name, variant)) if paired else None,
            variant=variant,
        )
    resource_file = path / f"resources-{budget:07d}.json"
    if not resource_file.is_file():
        save_json(
            resource_file,
            {
                "seconds_including_final_save": prior_seconds + perf_counter() - started,
                "samples": len(samples),
                "resources": resources(samples),
                "storage": read(path / "storage.json"),
                "cuda_peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
            },
        )
    return result


def smoke(root, config, plan, perf):
    path = root / "smoke.json"
    if path.is_file():
        return read(path)
    if not (root / "smoke" / "complete-0020000.json").is_file():
        execute(root, "smoke", 16_000, config, plan, perf)
    result = execute(root, "smoke", 20_000, config, plan, perf)
    first = torch.load(root / "smoke/weights/0000000.pt", weights_only=True, map_location="cpu")
    last_path = root / "smoke/weights/0020000.pt"
    last = torch.load(last_path, weights_only=True, map_location="cpu")
    delta = max(
        (value - first["online"][key]).abs().max().item() for key, value in last["online"].items()
    )
    if result["updates"] != 2500 or delta <= 0:
        raise ValueError("CNN smoke did not perform the expected updates")
    from chrome_dino.cnn_replay import record

    proof = record(root / "smoke-evidence", last_path, phase1_seeds()["development"][0])
    result = {
        "progress": result,
        "weight_max_difference": delta,
        "restored_at": 16_000,
        "replay": proof,
    }
    save_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--vault", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/phase5.toml"))
    parser.add_argument("stage", choices=("prepare", "benchmark", "smoke", "pilot", "all"))
    args = parser.parse_args()
    configure()
    config = DQNConfig.load(args.config)
    if config != DQNConfig.load(Path("configs/phase3_1.toml")):
        raise ValueError(
            "main CNN settings must match the archived HDDQN optimizer and exploration"
        )
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    with session(root):
        if not (root / "archive-before.json").is_file():
            save_json(root / "archive-before.json", prior_snapshot(root))
        if not (root / "training-seeds.json").is_file():
            prepare(root, args.vault)
        if args.stage == "prepare":
            return
        plan = read(root / "training-seeds.json")["runs"]
        check_native(root)
        performance = benchmark(root, config, plan["benchmark"])
        if args.stage == "benchmark":
            return
        smoke(root, config, plan["smoke"], performance)
        if args.stage == "smoke":
            return
        pilot = execute(root, "pilot", 50_000, config, plan["pilot"], performance)
        save_json(root / "pilot.json", pilot)
        if args.stage == "pilot":
            return
        results = {}
        for name in RUNS:
            torch.cuda.reset_peak_memory_stats()
            print(json.dumps({"event": "start_or_resume", "run": name}), flush=True)
            results[name] = execute(
                root, name, 1_000_000, config, plan[name], performance, paired=True
            )
            if results[name]["updates"] != 247_500:
                raise ValueError("main CNN budget did not produce the required 247,500 updates")
        save_json(
            root / "trained.json",
            {
                "runs": results,
                "transitions": sum(row["step"] for row in results.values()),
                "updates": sum(row["updates"] for row in results.values()),
            },
        )


if __name__ == "__main__":
    main()
