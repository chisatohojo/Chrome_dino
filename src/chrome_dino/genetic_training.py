"""Sequential genetic generations on a resumable queue of isolated Chrome episodes."""

import json
import shutil
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from . import CHROMIUM_ENV_VERSION
from .chromium_observation import OBSERVATION_VERSION
from .config import EpisodeConfig, ExperimentConfig
from .dqn_training import ChromeBatch, Episode, digest_file, digest_state, save_immutable
from .evaluation import EXPECTED_BUILD, save_json
from .genetic import (
    GeneticPolicy,
    breed,
    diversity,
    gene_hash,
    genes_from_weights,
    initial_population,
    rank_population,
    torch_weights,
)

RUNS = tuple(f"GA-{label}" for label in "ABC")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_manifest(name, config, workers, seed_spec, panel):
    return {
        "schema": 1,
        "experiment": name,
        "policy": "fixed_ga",
        "inference": "numpy_float32_single",
        "browser": EXPECTED_BUILD,
        "environment_version": CHROMIUM_ENV_VERSION,
        "observation": OBSERVATION_VERSION,
        "ga": asdict(config),
        "workers": workers,
        "seeds_sha256": digest_state(seed_spec),
        "panel_sha256": digest_state(panel.tolist()),
    }


@contextmanager
def open_batch(workers, max_steps):
    training = ExperimentConfig(episode=EpisodeConfig(max_steps))
    with ChromeBatch(workers) as browser:
        for env in browser.envs:
            env.config = training
        yield browser


def publish_model(path, manifest, step, generation, individual, genome):
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["step"], saved["generation"], saved["individual"], saved["manifest"]) != (
            step,
            generation,
            individual,
            manifest,
        ):
            raise ValueError("saved individual metadata differs")
        if gene_hash(genes_from_weights(saved["online"])) != individual["sha256"]:
            raise ValueError("saved individual genome checksum differs")
        return
    save_immutable(
        path,
        {
            "manifest": manifest,
            "step": step,
            "generation": generation,
            "individual": individual,
            "online": torch_weights(genome),
        },
    )


def restore_checkpoint(root, cursor, manifest):
    receipts = sorted(
        [*([cursor] if cursor.is_file() else []), *(root / "receipts").glob("*.json")],
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    checked = set()
    for receipt in receipts:
        try:
            head = read(receipt)
            path = root / head["path"]
            if path in checked:
                continue
            checked.add(path)
            if digest_file(path) != head["sha256"]:
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["manifest"] != manifest:
                raise ValueError("checkpoint manifest differs")
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if receipt != cursor:
            print(json.dumps({"event": "recovered_checkpoint", "step": state["step"]}), flush=True)
        return state
    raise ValueError("no checkpoint has a valid recorded checksum")


def episode_result(job, course, episode, state, reason):
    row = episode.report(state["tick"], reason)
    return {
        **row,
        "individual_index": job,
        "course": course,
        "steps": state["tick"],
        "distance": float(state["distance"]),
        "collision_estimate": (state["obstacles"][0]["kind"] if state["obstacles"] else "unknown")
        if reason == "collision"
        else None,
        "action_ratios": [value / state["tick"] for value in row["selections"]],
    }


def publish_generation(root, manifest, state, ranked, panel):
    generation = state["generation"]
    best = ranked[0]
    scores = [r["fitness"] for r in ranked]
    fitness = {
        "maximum": max(scores),
        "minimum": min(scores),
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "q1": float(np.quantile(scores, 0.25)),
        "q3": float(np.quantile(scores, 0.75)),
    }
    report = {
        "generation": generation,
        "step": state["step"],
        "courses": state["courses"],
        "ranked": [
            {**row, "rank": i + 1, "elite": i < manifest["ga"]["elite"]}
            for i, row in enumerate(ranked)
        ],
        "episodes": sorted(
            state["episodes"], key=lambda row: (row["individual_index"], row["course"])
        ),
        "fitness": fitness,
        "diversity": diversity(state["genes"].numpy(), panel),
    }
    destination = root / "generations" / f"{generation:05d}.json"
    if destination.exists():
        if read(destination) != report:
            raise ValueError(f"completed generation differs: {generation}")
    else:
        save_json(destination, report)
    publish_model(
        root / "weights" / f"{generation:05d}.pt",
        manifest,
        state["step"],
        generation,
        best,
        state["genes"][best["index"]].numpy(),
    )


def train(root, name, config, seeds, workers, panel, *, pause_after=None, batch_factory=open_batch):
    root.mkdir(parents=True, exist_ok=True)
    manifest = training_manifest(name, config, workers, seeds, panel)
    metadata, cursor, complete = (
        root / name for name in ("manifest.json", "latest.json", "complete.json")
    )
    if metadata.exists():
        if read(metadata) != manifest:
            raise ValueError("resume requires the original GA settings")
    else:
        save_json(metadata, manifest)
    if complete.exists():
        return read(complete)
    streams = {
        key: np.random.default_rng(seeds[key])
        for key in ("initial", "parents", "mutation", "immigrants")
    }
    fresh = not cursor.exists() and not (root / "receipts").is_dir()
    if not fresh:
        state = restore_checkpoint(root, cursor, manifest)
        for key, rng in streams.items():
            rng.bit_generator.state = state["rng"][key]
    else:
        genes, population = initial_population(config, streams["initial"])
        state = {
            "manifest": manifest,
            "generation": 0,
            "step": 0,
            "genes": torch.from_numpy(genes),
            "population": population,
            "next_job": 0,
            "episodes": [],
            "active": [],
            "courses": seeds["courses"][0],
            "done_episodes": 0,
            "done_individuals": 0,
            "complete_generations": 0,
            "seconds": 0.0,
            "restore_steps": 0,
        }
        publish_model(root / "weights" / "initial.pt", manifest, 0, -1, population[0], genes[0])

    def evaluate_generation():
        ranked = rank_population(state["population"], state["episodes"], config.courses)
        return ranked, ranked[0]["fitness"]

    def advance(ranked):
        new = state["generation"] + 1
        genes, population = breed(config, new, state["genes"].numpy(), ranked, streams)
        state.update(genes=torch.from_numpy(genes), population=population)

    return drive_generations(
        root,
        name,
        config,
        seeds,
        workers,
        state,
        fresh,
        make_policies=lambda: [GeneticPolicy(row) for row in state["genes"].numpy()],
        evaluate_generation=evaluate_generation,
        publish=lambda ranked: publish_generation(root, manifest, state, ranked, panel),
        advance=advance,
        snapshot=lambda: state.update(
            rng={key: rng.bit_generator.state for key, rng in streams.items()}
        ),
        pause_after=pause_after,
        batch_factory=batch_factory,
    )


def drive_generations(
    root,
    name,
    config,
    seeds,
    workers,
    state,
    fresh,
    *,
    make_policies,
    evaluate_generation,
    publish,
    advance,
    snapshot,
    pause_after,
    batch_factory,
):
    """Execute the deterministic episode queue shared by population experiments."""
    cursor = root / "latest.json"
    complete = root / "complete.json"
    wall_before, started = state["seconds"], perf_counter()
    running = {}

    def checkpoint_state(reason, browser):
        if shutil.disk_usage(root).free < 1024**3:
            raise OSError("population experiment storage has less than 1 GiB available")
        state["seconds"] = wall_before + perf_counter() - started
        snapshot()
        state["active"] = [
            {
                "slot": slot,
                "job": job,
                "episode": asdict(ep),
                "state_sha256": digest_state(browser.envs[slot].state),
            }
            for slot, (job, ep, _) in sorted(running.items())
        ]
        path = save_immutable(root / "full" / f"{state['step']:07d}-{reason}.pt", state)
        receipt = {
            "path": path.relative_to(root).as_posix(),
            "sha256": digest_file(path),
            "step": state["step"],
            "generation": state["generation"],
        }
        save_json(root / "receipts" / f"{path.stem}.json", receipt)
        save_json(cursor, receipt)

    with batch_factory(workers, config.max_steps) as browser:
        if fresh:
            checkpoint_state("initial", browser)
        for active in state["active"]:
            slot, job = active["slot"], active["job"]
            episode = Episode(**active["episode"])
            env = browser.envs[slot]
            observation, _ = env.reset(seed=episode.seed)
            for action in episode.actions:
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    raise ValueError("active episode ended during restoration")
            if digest_state(env.state) != active["state_sha256"]:
                raise ValueError("restored episode differs")
            state["restore_steps"] += len(episode.actions)
            running[slot] = job, episode, observation

        def fill(slot):
            if state["next_job"] >= config.population * config.courses:
                return
            job = state["next_job"]
            seed = state["courses"][job % config.courses]
            env = browser.envs[slot]
            running[slot] = job, Episode(seed, job), env.reset(seed=seed)[0]
            state["next_job"] += 1

        policies = make_policies()
        next_checkpoint = (state["step"] // config.interval + 1) * config.interval
        while True:
            if len(state["episodes"]) == config.population * config.courses:
                ranked, best_fitness = evaluate_generation()
                count = state["generation"] + 1
                if state["complete_generations"] < count:
                    state["complete_generations"] = count
                    checkpoint_state("generation", browser)
                publish(ranked)
                print(
                    json.dumps(
                        {
                            "run": name,
                            "generation": state["generation"],
                            "step": state["step"],
                            "fitness": best_fitness,
                        }
                    ),
                    flush=True,
                )
                if state["step"] < config.budget and (
                    pause_after is None or state["step"] < pause_after
                ):
                    new = state["generation"] + 1
                    advance(ranked)
                    state.update(
                        generation=new, courses=seeds["courses"][new], episodes=[], next_job=0
                    )
                    policies = make_policies()
            finished = state["step"] == config.budget
            if finished or (pause_after is not None and state["step"] >= pause_after):
                checkpoint_state("end" if finished else "paused", browser)
                final = {
                    key: state[key]
                    for key in (
                        "step",
                        "generation",
                        "complete_generations",
                        "done_episodes",
                        "done_individuals",
                        "seconds",
                        "restore_steps",
                    )
                }
                final.update(
                    active_episodes=len(running),
                    partial_completed_episodes=len(state["episodes"])
                    if len(state["episodes"]) < config.population * config.courses
                    else 0,
                )
                if finished:
                    save_json(complete, final)
                return final
            for slot in range(workers):
                if slot not in running:
                    fill(slot)
            slots = sorted(running)[: config.budget - state["step"]]
            pending = []
            for slot in slots:
                job, episode, observation = running[slot]
                env = browser.envs[slot]
                action = policies[job // config.courses].act(observation)
                pending.append(
                    (slot, job, episode, action, env.state, browser.pool.submit(env.step, action))
                )
            for slot, job, episode, action, before, future in pending:
                obs, reward, term, trunc, info = future.result()
                env = browser.envs[slot]
                state["step"] += 1
                episode.step(action, False, reward, before, env.state)
                if term or trunc:
                    index, course = divmod(job, config.courses)
                    state["episodes"].append(
                        episode_result(index, course, episode, env.state, info["end_reason"])
                    )
                    state["done_episodes"] += 1
                    state["done_individuals"] += (
                        sum(row["individual_index"] == index for row in state["episodes"])
                        == config.courses
                    )
                    del running[slot]
                else:
                    running[slot] = job, episode, obs
            if state["step"] >= next_checkpoint:
                checkpoint_state("interval", browser)
                next_checkpoint = (state["step"] // config.interval + 1) * config.interval
