"""Measure independent synchronous Chrome environments using Windows spawn."""

import argparse
import json
from contextlib import suppress
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from statistics import median
from time import perf_counter, sleep

import psutil

from chrome_dino.controls import Action
from chrome_dino.evaluation import locked_env, save_json

MIB = 1024**2
RESERVE = 2048 * MIB


def _worker(index, event, inbox, deadline, allow, inject_failure=False):
    try:
        with locked_env(allow) as env:
            start = perf_counter()
            env.reset(seed=4321 + index)
            inbox.put(
                (
                    "ready",
                    index,
                    env.backend._process.pid,
                    env.backend._profile.name,
                    perf_counter() - start,
                    env.backend.identity,
                )
            )
            if not event.wait(30):
                raise TimeoutError("benchmark start was never signalled")
            if inject_failure:
                raise RuntimeError("injected benchmark fault")
            steps, resets = 0, []
            while perf_counter() < deadline.value:
                _, _, terminated, truncated, _ = env.step(Action.NOOP)
                steps += 1
                if terminated or truncated:
                    start = perf_counter()
                    env.reset(seed=4321 + index + len(resets) + 1)
                    resets.append(perf_counter() - start)
            inbox.put(("done", index, steps, resets))
    except Exception as error:  # noqa: BLE001 - relay child failures to the supervisor
        inbox.put(("error", index, repr(error)))


def trial(n, duration, allow=False, inject_failure=False):
    context = get_context("spawn")
    go, messages, end = context.Event(), context.Queue(), context.Value("d", 0.0)
    processes = [
        context.Process(target=_worker, args=(i, go, messages, end, allow, inject_failure))
        for i in range(n)
    ]
    owned = {}
    profiles, ready, errors, done = set(), {}, [], {}
    peak_rss, samples, system_cpu = 0, [], []
    cpu_first, cpu_last = {}, {}
    started = perf_counter()

    def sample(active=False):
        pids = set()
        for worker in processes:
            if worker.pid is None:
                continue
            try:
                process = psutil.Process(worker.pid)
                for child in (process, *process.children(recursive=True)):
                    owned[child.pid] = child
                    pids.add(child.pid)
            except psutil.NoSuchProcess:
                continue
        rss = 0
        for pid in pids:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                process = owned[pid]
                rss += process.memory_info().rss
                if active:
                    cpu = process.cpu_times()
                    cpu_last[pid] = cpu.user + cpu.system
                    cpu_first.setdefault(pid, cpu_last[pid])
        return rss

    def receive(message):
        kind, index, *data = message
        if kind == "ready":
            pid, profile, startup, identity = data
            profiles.add(profile)
            with suppress(psutil.NoSuchProcess):
                owned[pid] = psutil.Process(pid)
            ready[index] = (startup, identity)
        elif kind == "done":
            done[index] = data
        else:
            errors.append({"worker": index, "error": data[0]})

    elapsed = 0.0
    try:
        for process in processes:
            process.start()
        while len(ready) < n and not errors:
            if perf_counter() - started > 30:
                errors.append({"error": "startup timeout"})
                break
            try:
                receive(messages.get(timeout=0.12))
            except Empty:
                pass
            peak_rss = max(peak_rss, sample())
            if psutil.virtual_memory().available < RESERVE:
                errors.append({"error": "available memory dropped below 2 GiB"})
        startup_total = perf_counter() - started
        if len({json.dumps(row[1], sort_keys=True) for row in ready.values()}) > 1:
            errors.append({"error": "Chrome build changed during trial"})
        if not errors:
            psutil.cpu_percent()
            peak_rss = max(peak_rss, sample(active=True))
            begin = perf_counter()
            end.value = begin + duration
            go.set()
            while perf_counter() < end.value and not errors:
                sleep(min(0.12, max(end.value - perf_counter(), 0)))
                peak_rss = max(peak_rss, sample(active=True))
                samples.append(psutil.virtual_memory().available)
                system_cpu.append(psutil.cpu_percent())
                while True:
                    try:
                        receive(messages.get_nowait())
                    except Empty:
                        break
                if samples[-1] < RESERVE:
                    errors.append({"error": "available memory dropped below 2 GiB"})
            elapsed = min(duration, perf_counter() - begin)
    finally:
        end.value = 0
        go.set()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=3.0)
        sample()
        while True:
            try:
                receive(messages.get_nowait())
            except Empty:
                break
        remaining = [p for p in owned.values() if p.is_running()]
        if remaining:
            errors.append({"error": "forced cleanup of benchmark-owned processes"})
            for process in remaining:
                with suppress(psutil.NoSuchProcess):
                    process.kill()
            psutil.wait_procs(remaining, timeout=3)
        for process in processes:
            if process.pid is not None:
                process.join(timeout=1)
        messages.close()
    residue = [p.pid for p in owned.values() if p.is_running()]
    profiles_remaining = sum(Path(profile).exists() for profile in profiles)
    if residue or profiles_remaining:
        errors.append({"error": "benchmark-owned resource remains after cleanup"})
    if len(done) != n and not errors:
        errors.append({"error": "workers ended without completion reports"})
    steps = [done[i][0] for i in sorted(done)]
    all_resets = [reset for row in done.values() for reset in row[1]]
    cpu = sum(cpu_last[pid] - first for pid, first in cpu_first.items())
    return {
        "workers": n,
        "target_seconds": duration,
        "steps": steps,
        "steps_per_s": sum(steps) / elapsed if elapsed else 0,
        "per_env_steps_per_s": [value / elapsed for value in steps] if elapsed else [],
        "tree_cpu_percent_machine": 100 * cpu / (elapsed * (psutil.cpu_count() or 1))
        if elapsed
        else 0,
        "system_cpu_percent_median": median(system_cpu) if system_cpu else None,
        "peak_tree_rss_mib": peak_rss / MIB,
        "minimum_available_mib": min(samples) / MIB if samples else None,
        "startup_s": startup_total,
        "per_worker_reset_initial_s": [row[0] for row in ready.values()],
        "reset_s_median": median(all_resets) if all_resets else None,
        "reset_count": len(all_resets),
        "errors": errors,
        "remaining_pids": residue,
        "remaining_profiles": profiles_remaining,
        "browser": next(iter(ready.values()))[1] if ready else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase1/parallel.json"))
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--allow-unvalidated", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeat < 1:
        parser.error("seconds and repetitions must be positive")
    results = {}
    per_env = 740 * MIB
    baseline = 0
    for n in (1, 2, 4, 8):
        available = psutil.virtual_memory().available
        required = n * per_env + RESERVE
        if available < required:
            results[str(n)] = {
                "skipped": "memory budget",
                "available_mib": available / MIB,
                "required_mib": required / MIB,
            }
        else:
            trials = []
            for _ in range(args.repeat):
                result = trial(n, args.seconds, args.allow_unvalidated)
                trials.append(result)
                if result["remaining_pids"] or result["remaining_profiles"]:
                    break
            valid = [row for row in trials if not row["errors"]]
            summary = {"trials": trials, "error_rate": 1 - len(valid) / len(trials)}
            if valid:
                for key in (
                    "steps_per_s",
                    "tree_cpu_percent_machine",
                    "system_cpu_percent_median",
                    "peak_tree_rss_mib",
                    "minimum_available_mib",
                    "startup_s",
                    "reset_s_median",
                ):
                    eligible = [row[key] for row in valid if row[key] is not None]
                    summary[key] = median(eligible) if eligible else None
                if n == 1:
                    baseline = summary["steps_per_s"]
                summary["speedup"] = summary["steps_per_s"] / baseline if baseline else None
                per_env = max(per_env, summary["peak_tree_rss_mib"] * MIB / n)
            results[str(n)] = summary
        save_json(args.output, results)
        print(
            json.dumps({str(n): {k: v for k, v in results[str(n)].items() if k != "trials"}}),
            flush=True,
        )
        if results[str(n)].get("error_rate", 0):
            break


if __name__ == "__main__":
    main()
