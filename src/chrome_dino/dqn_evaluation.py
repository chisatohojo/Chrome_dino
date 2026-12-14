"""Greedy, held-aside evaluation and replay-aligned network measurements."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import CHROMIUM_ENV_VERSION
from .action_hold import ActionHold, Decision
from .chromium_observation import OBSERVATION_VERSION
from .chromium_replay import record_episode, verify_replay
from .controls import ACTION_KEYS
from .ddqn_diagnostics import EncounterTracker, resolved_pass_rates
from .dqn import ALGORITHMS, QNetwork
from .dqn_training import ChromeBatch, Episode, digest_file, normalized_manifest, write_event
from .evaluation import EXPECTED_BUILD, aggregate, locked_env, save_json
from .evaluation_seeds import phase1_seeds

MAJOR = (0, 100_000, 500_000, 1_000_000)
MAIN = ("DQN-A", "DQN-B", "DQN-C")
VIDEO_INDEX = 0


def load_weights(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    manifest = checkpoint["manifest"] = normalized_manifest(checkpoint["manifest"])
    if manifest.get("observation", "").startswith("chromium-gray-"):
        from .cnn_replay import model_from_checkpoint

        return model_from_checkpoint(checkpoint), checkpoint
    if manifest.get("dqn", {}).get("algorithm", "dqn") not in ALGORITHMS:
        raise ValueError("unrecognized checkpoint algorithm")
    if (manifest["browser"], manifest["environment_version"], manifest["observation"]) != (
        EXPECTED_BUILD,
        CHROMIUM_ENV_VERSION,
        OBSERVATION_VERSION,
    ):
        raise ValueError("checkpoint environment differs from the pinned evaluation")
    if manifest.get("policy") == "fixed_ga":
        from .genetic import GeneticPolicy, gene_hash, genes_from_weights

        genes = genes_from_weights(checkpoint["online"])
        if gene_hash(genes) != checkpoint["individual"]["sha256"]:
            raise ValueError("genetic checkpoint genome checksum differs")
        return GeneticPolicy(genes), checkpoint
    with torch.random.fork_rng(devices=[]):
        model = QNetwork().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["online"])
    return model, checkpoint


def evaluate_model(
    browser: ChromeBatch,
    weights: Path,
    split: str,
    count: int,
    output: Path,
    *,
    track_obstacles: bool = False,
    track_dynamics: bool = False,
) -> dict:
    seeds = phase1_seeds()[split][:count]
    checksum = digest_file(weights)
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        if (prior["weights_sha256"], prior["split"], prior["seeds"]) != (checksum, split, seeds):
            raise ValueError(f"evaluation provenance changed: {output}")
        return prior
    topology_evolution = weights.suffix == ".json"
    if topology_evolution:
        from .neat_training import load_model

        model, checkpoint = load_model(weights)
    else:
        model, checkpoint = load_weights(weights)
    evolved = checkpoint["manifest"].get("policy") in ("fixed_ga", "neat")
    pixels = checkpoint["manifest"].get("observation", "").startswith("chromium-gray-")
    track_dynamics = track_dynamics or topology_evolution or pixels
    track_obstacles = track_obstacles or evolved or track_dynamics
    result = []
    pending = iter(enumerate(seeds))
    slots = {}
    trackers = {}
    high_speed_ticks = {}
    night_ticks = {}
    started = perf_counter()

    def reserve(index):
        item = next(pending, None)
        if item is None:
            slots.pop(index, None)
        else:
            episode, seed = item
            env = browser.envs[index]
            start = perf_counter()
            ob, _ = env.reset(seed=seed)
            slots[index] = (Episode(seed, episode), ob, start)
            if track_obstacles:
                trackers[index] = EncounterTracker()
                trackers[index].advance(env.state)
            if track_dynamics:
                high_speed_ticks[index] = 0
                night_ticks[index] = 0

    for slot in range(browser.n):
        reserve(slot)
    with torch.inference_mode():
        while slots:
            ids = list(slots)
            if evolved:
                actions = [model.act(slots[i][1]) for i in ids]
            else:
                observations = np.stack([slots[i][1] for i in ids])
                actions = model(torch.from_numpy(observations)).argmax(1).tolist()
            previous = [browser.envs[i].state for i in ids]
            futures = [
                browser.pool.submit(browser.envs[i].step, action) for i, action in zip(ids, actions)
            ]
            for i, action, before, future in zip(ids, actions, previous, futures):
                obs, reward, term, trunc, info = future.result()
                env = browser.envs[i]
                episode, _, start = slots[i]
                episode.step(action, False, reward, before, env.state)
                if track_dynamics:
                    high_speed_ticks[i] += env.state["speed"] >= 8.5
                    night_ticks[i] += env.state["night"]
                if track_obstacles:
                    tracker = trackers[i]
                    tracker.observe(before)
                    tracker.advance(env.state)
                if term or trunc:
                    row = episode.report(checkpoint["step"], info["end_reason"])
                    row.update(
                        {
                            "episode": episode.index,
                            "environment_seed": episode.seed,
                            "steps": info["frame"],
                            "seconds": perf_counter() - start,
                            "action_counts": row["selections"],
                            "reached_maximum_speed": row["max_speed"],
                            "collision_estimate": (
                                env.state["obstacles"][0]["kind"]
                                if term and env.state["obstacles"]
                                else "unknown"
                                if term
                                else None
                            ),
                        }
                    )
                    if track_obstacles:
                        row["obstacle_encounters"] = [
                            {key: value for key, value in event.items() if key != "samples"}
                            for event in trackers.pop(i).encounters
                        ]
                        row["distance"] = env.state["distance"]
                    if track_dynamics:
                        row["high_speed_ticks"] = high_speed_ticks.pop(i)
                        row["night_ticks"] = night_ticks.pop(i)
                        row["night_collision"] = bool(term and env.state["night"])
                    result.append(row)
                    reserve(i)
                else:
                    slots[i] = (episode, obs, start)
    result.sort(key=lambda row: row["episode"])
    summary = aggregate(result)
    summary["first_pass_rate"] = sum(r["passed"] >= 1 for r in result) / len(result)
    summary["second_pass_rate"] = sum(r["passed"] >= 2 for r in result) / len(result)
    summary["bird_band_rate"] = sum(r["bird"] for r in result) / len(result)
    if track_obstacles:
        events = Counter(
            (e["kind"], e["outcome"]) for row in result for e in row["obstacle_encounters"]
        )
        summary["obstacles"] = resolved_pass_rates(events)
        summary["third_pass_rate"] = sum(row["passed"] >= 3 for row in result) / len(result)
        summary["wall_seconds"] = perf_counter() - started
    if track_dynamics:
        birds = [
            event
            for row in result
            for event in row["obstacle_encounters"]
            if event["kind"] == "pterodactyl"
        ]
        altitudes = {}
        for height in sorted({event["altitude"] for event in birds}):
            outcomes = Counter(event["outcome"] for event in birds if event["altitude"] == height)
            counts = {("pterodactyl", outcome): n for outcome, n in outcomes.items()}
            altitudes[str(height)] = resolved_pass_rates(counts)["pterodactyl"]
        nighttime = sum(row["night_ticks"] for row in result)
        daytime = sum(row["steps"] for row in result) - nighttime
        night_collisions = sum(row["night_collision"] for row in result)
        day_collisions = sum(row["reason"] == "collision" for row in result) - night_collisions
        summary.update(
            fifth_pass_rate=sum(row["passed"] >= 5 for row in result) / len(result),
            tenth_pass_rate=sum(row["passed"] >= 10 for row in result) / len(result),
            high_speed_seconds=sum(row["high_speed_ticks"] for row in result) / 60,
            bird_encounters=len(birds),
            bird_altitudes=altitudes,
            day_seconds=daytime / 60,
            night_seconds=nighttime / 60,
            night_episodes=sum(row["night_ticks"] > 0 for row in result),
            night_collisions=night_collisions,
            day_collisions=day_collisions,
            day_collisions_per_minute=day_collisions * 3600 / daytime if daytime else None,
            night_collisions_per_minute=night_collisions * 3600 / nighttime if nighttime else None,
        )
    output_data = {
        "model": checkpoint["manifest"]["experiment"],
        "step": checkpoint["step"],
        "weights_sha256": checksum,
        "split": split,
        "seeds": seeds,
        "epsilon": 0.0,
        "summary": summary,
        "episodes": result,
    }
    if evolved:
        output_data.update(generation=checkpoint["generation"], individual=checkpoint["individual"])
    save_json(output, output_data)
    print(
        json.dumps(
            {k: output_data[k] for k in ("model", "step", "split")}
            | {
                "count": count,
                "median": summary["median"],
                "first_pass": summary["first_pass_rate"],
            }
        ),
        flush=True,
    )
    return output_data


def by_step(run: Path) -> dict[int, Path]:
    result = {}
    for path in sorted((run / "weights").glob("*.pt")):
        result[int(path.stem.split("-")[0])] = path
    return result


def eval_path(root, name, step, split, count):
    return root / "evaluation" / name / f"{split}{count}-{step:07d}.json"


def assess_run(root, browser, name, *, finalize=False):
    weights = by_step(root / name)
    small = {}
    for step, path in weights.items():
        small[step] = evaluate_model(
            browser,
            path,
            "development",
            8,
            eval_path(root, name, step, "development", 8),
        )
    if not finalize:
        return
    if 1_000_000 not in weights:
        raise ValueError(f"{name} must reach the planned 1,000,000 transitions before finalizing")

    def merit(data):
        summary = data["summary"]
        return summary["median"], summary["mean"], -data["step"]

    leading = max(small.values(), key=merit)["step"]
    development = {
        step: evaluate_model(
            browser,
            weights[step],
            "development",
            32,
            eval_path(root, name, step, "development", 32),
        )
        for step in sorted({leading, *MAJOR})
    }
    selected = max(development.values(), key=merit)["step"]
    destination = root / "evaluation" / name / "selection.json"
    decision = {
        "development_candidates": sorted(development),
        "selected_step": selected,
        "selected_sha256": digest_file(weights[selected]),
        "end_step": 1_000_000,
        "end_sha256": digest_file(weights[1_000_000]),
    }
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != decision:
            raise ValueError("the validation selection was already frozen")
    else:
        save_json(destination, decision)
    for step in sorted({selected, 1_000_000}):
        evaluate_model(
            browser,
            weights[step],
            "validation",
            64,
            eval_path(root, name, step, "validation", 64),
        )


def network_frame(model, observation):
    with torch.inference_mode():
        first, second, q = model.activations(torch.from_numpy(observation[None]))
    return first[0].tolist(), second[0].tolist(), q[0].tolist()


class TracePolicy:
    def __init__(self, rng_seed, epsilon, hold_range=None):
        self.rng = np.random.default_rng(rng_seed)
        self.epsilon = epsilon
        self.hold = (
            ActionHold(
                1,
                *hold_range,
                self.rng,
                np.random.default_rng(np.random.SeedSequence([rng_seed, 12])),
            )
            if hold_range
            else None
        )

    def decide(self, greedy):
        if self.hold is not None:
            return self.hold.decide(1, self.epsilon, lambda _: [greedy])[0]
        if self.rng.random() < self.epsilon:
            return Decision(int(self.rng.integers(3)), "start", 0, 1)
        return Decision(greedy, "greedy", 0, 0)


def record_network(path: Path, weights: Path, seed: int, *, epsilon=0.0, rng_seed=9317, png=False):
    from .controls import Action

    model, checkpoint = load_weights(weights)
    checksum = digest_file(weights)
    path.mkdir(parents=True, exist_ok=True)
    replay_path, nn_path = path / "replay.jsonl", path / "nn.jsonl"
    config = checkpoint["manifest"].get("dqn", {})
    ga = ga_trace_metadata(checkpoint)
    if ga and epsilon:
        raise ValueError("genetic replay requires the recorded greedy policy")
    hold_range = (
        [config["hold_min"], config["hold_max"]]
        if config.get("exploration_mode") == "action_hold" and epsilon
        else None
    )
    policy = TracePolicy(rng_seed, epsilon, hold_range)
    with locked_env() as env:
        obs, _ = env.reset(seed=seed)
        with (
            record_episode(replay_path, env, snapshots=True) as step,
            nn_path.open(
                "x",
                encoding="utf-8",
                buffering=1,
            ) as trace,
        ):
            write_event(
                trace,
                {
                    "kind": "header",
                    "model": checkpoint["manifest"]["experiment"],
                    "checkpoint_step": checkpoint["step"],
                    "weights_sha256": checksum,
                    "seed": seed,
                    "epsilon": epsilon,
                    "exploration_seed": rng_seed,
                    "hold_range": hold_range,
                    **ga,
                },
            )
            while True:
                first, second, q = network_frame(model, obs)
                greedy = int(np.argmax(q))
                decision = policy.decide(greedy)
                action = decision.action
                frame = env.state["tick"]
                record = {
                    "kind": "frame",
                    "frame": frame,
                    "next_frame": frame + 1,
                    "observation": obs.tolist(),
                    "hidden1": first,
                    "hidden2": second,
                    "q": q,
                    "greedy": greedy,
                    "action": action,
                    "exploratory": decision.source != "greedy",
                    "source": decision.source,
                    "hold_remaining": decision.remaining,
                    "hold_drawn": decision.drawn,
                }
                obs, reward, terminated, truncated, _ = step(ACTION_KEYS[Action(action)])
                if ga:
                    record["action_scores"] = record.pop("q")
                    record["score_after"] = env.state["score"]
                    record["alive_after"] = not terminated
                write_event(trace, {**record, "reward": reward})
                if terminated or truncated:
                    break
    verify_network(path, weights)
    result = verify_replay(replay_path, frames=path / "png" if png else None)
    save_json(path / "verified.json", {**result, "weights_sha256": checksum, "epsilon": epsilon})
    return result


def ga_trace_metadata(checkpoint):
    if checkpoint["manifest"].get("policy") != "fixed_ga":
        return {}
    individual = checkpoint["individual"]
    return {
        "policy": "fixed_ga",
        "generation": checkpoint["generation"],
        "individual_id": individual["id"],
        "parent_id": individual["parent_id"],
        "genome_sha256": individual["sha256"],
    }


def verify_network(path, weights):
    from .simulation import Keys

    model, checkpoint = load_weights(weights)
    ga = ga_trace_metadata(checkpoint)
    with (
        (path / "nn.jsonl").open(encoding="utf-8") as stream,
        (path / "replay.jsonl").open(encoding="utf-8") as replay,
        locked_env() as env,
    ):
        header = json.loads(next(stream))
        source = json.loads(next(replay))
        if (header["weights_sha256"], header["seed"]) != (digest_file(weights), source["seed"]):
            raise ValueError("network evidence provenance differs")
        if any(header.get(key) != value for key, value in ga.items()):
            raise ValueError("genetic ancestry differs from the replayed weights")
        policy = TracePolicy(
            header["exploration_seed"], header["epsilon"], header.get("hold_range")
        )
        obs, _ = env.reset(seed=header["seed"])
        for line in replay:
            actual = json.loads(line)
            if actual["record"] == "end":
                if stream.read(1):
                    raise ValueError("unexpected extra NN frames")
                return
            expected = json.loads(next(stream))
            if expected["frame"] != env.state["tick"] or expected["next_frame"] != actual["tick"]:
                raise ValueError("pre-action observation is misaligned")
            np.testing.assert_array_equal(
                obs, np.asarray(expected["observation"], dtype=np.float32)
            )
            calculated = network_frame(model, obs)
            for key, values in zip(
                ("hidden1", "hidden2", "action_scores" if ga else "q"), calculated, strict=True
            ):
                np.testing.assert_allclose(expected[key], values, atol=1e-7, rtol=1e-6)
            greedy = int(np.argmax(calculated[-1]))
            decision = policy.decide(greedy)
            action, explored = decision.action, decision.source != "greedy"
            if "source" in expected and (
                expected["source"],
                expected["hold_remaining"],
                expected["hold_drawn"],
            ) != (decision.source, decision.remaining, decision.drawn):
                raise ValueError("recorded exploration decision differs")
            if (action, greedy, explored, asdict(ACTION_KEYS[action])) != (
                expected["action"],
                expected["greedy"],
                expected["exploratory"],
                actual["input"],
            ):
                raise ValueError("recorded action differs from recomputed inference")
            obs, reward, _, _, _ = env.step_keys(Keys(**actual["input"]))
            if reward != expected["reward"] or env.state != actual["state"]:
                raise ValueError("network trace produced a different game transition")
            if ga and (expected["score_after"], expected["alive_after"]) != (
                env.state["score"],
                not env.state["crashed"],
            ):
                raise ValueError("genetic network trace score or survival differs")
        raise ValueError("missing replay footer")


def growth(root: Path):
    result = {}
    seeds = phase1_seeds()["development"]
    for name in MAIN:
        weights = by_step(root / name)
        decision = json.loads((root / "evaluation" / name / "selection.json").read_text())
        stages = {
            "untrained": 0,
            "early": 10_000,
            "middle": 500_000,
            "late": 900_000,
            "final": 1_000_000,
            "selected": decision["selected_step"],
        }
        learned = next(
            (
                step
                for step in sorted(weights)
                if json.loads(eval_path(root, name, step, "development", 8).read_text())["summary"][
                    "first_pass_rate"
                ]
                >= 0.5
            ),
            None,
        )
        if learned is not None:
            stages["first_pass"] = learned
        evidence = {}
        for step in sorted(set(stages.values())):
            path = root / "growth" / name / f"{step:07d}"
            if not (path / "verified.json").exists():
                record_network(
                    path,
                    weights[step],
                    seeds[VIDEO_INDEX],
                    png=name == "DQN-A" and step in (0, decision["selected_step"]),
                )
            evidence[str(step)] = json.loads((path / "verified.json").read_text())
        result[name] = {
            "stages": stages,
            "first_pass_reached": learned is not None,
            "evidence": evidence,
        }
    path = root / "growth" / "exploration-example"
    if not (path / "verified.json").exists():
        record_network(path, by_step(root / "DQN-A")[0], seeds[VIDEO_INDEX], epsilon=1.0)
    save_json(root / "growth" / "index.json", result)


def paired_validation(root: Path, baseline: Path) -> dict:
    rows = [json.loads(line) for line in baseline.read_text(encoding="utf-8").splitlines()]
    reference = {}
    for row in rows:
        reference.setdefault(row["agent"]["id"], {})[row["environment_seed"]] = row["score"]
    comparison = {}
    for name in MAIN:
        files = sorted((root / "evaluation" / name).glob("validation64-*.json"))
        comparison[name] = {}
        for path in files:
            data = json.loads(path.read_text())
            comparison[name][str(data["step"])] = {}
            for agent, scores in reference.items():
                differences = [
                    row["score"] - scores[row["environment_seed"]] for row in data["episodes"]
                ]
                counts = Counter(int(np.sign(value)) for value in differences)
                comparison[name][str(data["step"])][agent] = {
                    "mean_difference": float(np.mean(differences)),
                    "median_difference": float(np.median(differences)),
                    "wins": counts[1],
                    "ties": counts[0],
                    "losses": counts[-1],
                }
    return comparison
