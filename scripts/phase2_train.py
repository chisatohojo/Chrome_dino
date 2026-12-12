"""Reserve training seeds, benchmark execution, or train a single vanilla DQN."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from shutil import which
from subprocess import SubprocessError, check_output
from threading import Event, Thread
from time import perf_counter

import psutil

from chrome_dino.dqn_seeds import prepare_training
from chrome_dino.evaluation import save_json


@contextmanager
def utilization():
    root = psutil.Process()
    stop = Event()
    data = {"rss_mib": [], "system_cpu_pct": [], "gpu_pct": [], "gpu_used_mib": []}
    psutil.cpu_percent()
    smi = which("nvidia-smi")

    def sample():
        while not stop.is_set():
            rss = 0
            for process in [root, *root.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            data["rss_mib"].append(rss / 1024**2)
            data["system_cpu_pct"].append(psutil.cpu_percent())
            if smi:
                try:
                    output = check_output(
                        [
                            smi,
                            "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=2,
                        text=True,
                    )
                    gpu, memory = output.splitlines()[0].split(",")
                    data["gpu_pct"].append(int(gpu))
                    data["gpu_used_mib"].append(int(memory))
                except (OSError, SubprocessError, ValueError, IndexError):
                    pass
            stop.wait(0.3)

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield data
    finally:
        stop.set()
        worker.join()


def microbenchmark(config):
    import torch

    from chrome_dino.dqn import DQN, Batch

    cpu = DQN(config, 701)
    observations = torch.ones((config.batch, 27))
    batch = Batch(
        observations,
        torch.zeros(config.batch, dtype=torch.long),
        torch.ones(config.batch),
        observations,
        torch.zeros(config.batch, dtype=torch.bool),
        torch.zeros(config.batch, dtype=torch.bool),
    )

    def time_calls(call, n, cuda=False):
        for _ in range(10):
            call()
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(n):
            call()
        if cuda:
            torch.cuda.synchronize()
        return (perf_counter() - start) * 1e6 / n

    with torch.inference_mode():
        micro = {
            "cpu_single_us": time_calls(lambda: cpu.online(observations[:1]), 2000),
            "cpu_batch64_us": time_calls(lambda: cpu.online(observations), 2000),
        }
    micro["cpu_update_us"] = time_calls(lambda: cpu.update(batch), 1000)
    cuda = torch.cuda.is_available()
    if cuda:
        gpu = DQN(replace(config, inference_sync_updates=10_000), 701, "cuda")
        samples = observations.cuda()
        gpu_batch = Batch(*(tensor.cuda() for tensor in batch))
        with torch.inference_mode():
            micro["gpu_batch64_us"] = time_calls(lambda: gpu.online(samples), 2000, cuda=True)
        micro["gpu_update_us"] = time_calls(lambda: gpu.update(gpu_batch), 1000, cuda=True)
        micro["gpu_to_cpu_sync_us"] = time_calls(gpu.sync_actor, 1000, cuda=True)
        del gpu, samples, gpu_batch
        torch.cuda.empty_cache()
    return micro


def benchmark(root, plan, config, *, four_only=False):
    import numpy as np
    import torch

    from chrome_dino.dqn_training import train

    path = root / ("benchmark-four.json" if four_only else "benchmark.json")
    if path.exists():
        raise FileExistsError(path)
    cuda = torch.cuda.is_available()
    micro = {} if four_only else microbenchmark(config)

    rows = {}
    cases = (
        ("cpu-bench-2", 2, "cpu"),
        ("cpu-bench-1", 1, "cpu"),
        ("cpu-bench-4", 4, "cpu"),
        ("cuda-bench-2", 2, "cuda"),
    )
    for name, n, device in cases:
        if four_only and n != 4:
            continue
        if device == "cuda" and not cuda:
            rows[name] = {"skipped": "torch.cuda.is_available() returned false"}
            continue
        available = psutil.virtual_memory().available / 1024**2
        if available < 740 * n + 2048:
            rows[name] = {
                "skipped": "memory guard",
                "available_mib": available,
                "required_mib": 740 * n + 2048,
            }
            continue
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with utilization() as samples:
            row = train(
                root / name,
                name,
                plan[name],
                replace(config, environments=n, warmup=0),
                6000,
                device=device,
            )
        rows[name] = {
            **row,
            "steps_per_s": row["step"] / row["seconds"],
            "torch_allocated_vram_mib": torch.cuda.max_memory_allocated() / 1024**2
            if device == "cuda"
            else 0,
            "utilization": {
                key: {"median": float(np.median(seq)), "max": max(seq)}
                for key, seq in samples.items()
                if seq
            },
        }
    save_json(
        path,
        {
            "micro": micro,
            "runs": rows,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cuda_available": cuda,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--vault", type=Path, required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--four-only", action="store_true")
    run = commands.add_parser("train")
    run.add_argument("experiment")
    run.add_argument("transitions", type=int)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--resume", type=Path)
    args = parser.parse_args()
    allocation = args.root / "training-seeds.json"
    if args.command == "prepare":
        prepare_training(args.vault, allocation)
        return
    import torch

    from chrome_dino.dqn import DQNConfig
    from chrome_dino.dqn_training import digest_state, normalized_manifest, train

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = DQNConfig.load(args.config)
    plan = json.loads(allocation.read_text(encoding="utf-8"))["runs"]
    if args.command == "benchmark":
        benchmark(args.root, plan, config, four_only=args.four_only)
    else:
        completed = args.root / args.experiment / f"complete-{args.transitions:07d}.json"
        if completed.is_file() and args.resume is None:
            saved = normalized_manifest(
                json.loads(completed.with_name("manifest.json").read_text())
            )
            if (saved["dqn"], saved["device"], saved["seeds_sha256"]) != (
                asdict(config),
                args.device,
                digest_state(plan[args.experiment]),
            ):
                raise ValueError("the completed run used another configuration")
            print(completed.read_text(encoding="utf-8"), flush=True)
            return
        train(
            args.root / args.experiment,
            args.experiment,
            plan[args.experiment],
            config,
            args.transitions,
            device=args.device,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
