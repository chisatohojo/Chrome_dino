"""Evaluate both frozen algorithms and write diagnostic evidence for Phase 3."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plot_phase2 import exploration_diagnostics

from chrome_dino.ddqn_diagnostics import (
    SPEED_EDGES,
    EncounterTracker,
    discounted_returns,
    encounter_summary,
    obstacle_kinds,
    replay_distribution,
    return_summary,
    stability,
    target_gap,
)
from chrome_dino.ddqn_pairing import MAIN, PAIRS, tensor_digest
from chrome_dino.dqn import QNetwork
from chrome_dino.dqn_evaluation import (
    assess_run,
    by_step,
    load_weights,
    record_network,
)
from chrome_dino.dqn_training import ChromeBatch, Episode, digest_file, key_holds
from chrome_dino.evaluation import locked_env, save_json
from chrome_dino.evaluation_seeds import phase1_seeds


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(root):
    with ChromeBatch(2) as browser:
        for name in MAIN:
            if not (root / name / "complete-1000000.json").is_file():
                raise ValueError(f"training budget is incomplete for {name}")
            assess_run(root, browser, name, finalize=True)


def metric_set(root, run):
    source = root / "evaluation" / run
    results = {
        split: [load(path) for path in sorted(source.glob(f"{split}-*.json"))]
        for split in ("development8", "development32", "validation64")
    }
    decision = load(source / "selection.json")
    by_end = {row["step"]: row["summary"]["median"] for row in results["validation64"]}
    summary = stability(
        results["development8"], by_end[decision["selected_step"]], by_end[1_000_000]
    )
    return results, decision, summary


def score_pairs(base_eval, ddqn_eval):
    result = {}
    for stage, base_step, ddqn_step in (
        ("selected", base_eval[1]["selected_step"], ddqn_eval[1]["selected_step"]),
        ("final", 1_000_000, 1_000_000),
    ):
        left = next(r for r in base_eval[0]["validation64"] if r["step"] == base_step)
        right = next(r for r in ddqn_eval[0]["validation64"] if r["step"] == ddqn_step)
        baseline = {e["environment_seed"]: e["score"] for e in left["episodes"]}
        if set(baseline) != {e["environment_seed"] for e in right["episodes"]}:
            raise ValueError("unpaired validation seed set")
        difference = np.asarray(
            [e["score"] - baseline[e["environment_seed"]] for e in right["episodes"]]
        )
        result[stage] = {
            "mean_difference": float(difference.mean()),
            "median_difference": float(np.median(difference)),
            "wins": int((difference > 0).sum()),
            "ties": int((difference == 0).sum()),
            "losses": int((difference < 0).sum()),
        }
    return result


def growth(root, metrics, names=MAIN):
    result = {}
    seed = phase1_seeds()["development"][0]
    for name in names:
        _, decision, stability_metrics = metrics[name]
        stages = {
            "untrained": 0,
            "early": 10_000,
            "middle": 500_000,
            "selected": decision["selected_step"],
            "final": 1_000_000,
        }
        if stability_metrics["drawdown"] >= 0.4:
            stages.update(
                before_drawdown=stability_metrics["drawdown_from"],
                drawdown_low=stability_metrics["drawdown_to"],
            )
            stages["prior_to_low"] = max(
                row["step"]
                for row in metrics[name][0]["development8"]
                if row["step"] < stages["drawdown_low"]
            )
        evidence = {}
        paths = by_step(root / name)
        for step in sorted(set(stages.values())):
            path = root / "growth" / name / f"{step:07d}"
            if not (path / "verified.json").exists():
                record_network(path, paths[step], seed)
            evidence[str(step)] = load(path / "verified.json")
        result[name] = {"stages": stages, "evidence": evidence}
    return result


def snapshots(source, name):
    return sorted((source / name / "full").glob("[0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt"))


def common_panel(base):
    panel = []
    rng = np.random.default_rng(31032)
    for step in (300_000, 1_000_000):
        path = base / "DQN-C" / "full" / f"{step:07d}.pt"
        buf = torch.load(path, weights_only=True, map_location="cpu")["replay"]["arrays"]
        indices = np.flatnonzero(~buf["terminated"].numpy())
        panel.append(buf["next_obs"][rng.choice(indices, 2048, replace=False)])
    return torch.cat(panel)


def full_diagnostics(base, root):
    panel = common_panel(base)
    online, target = QNetwork().eval(), QNetwork().eval()
    result = {}
    for left, right in PAIRS:
        for source, name in ((base, left), (root, right)):
            result[name] = {}
            for path in snapshots(source, name):
                file = torch.load(path, weights_only=True, map_location="cpu")
                online.load_state_dict(file["online"])
                target.load_state_dict(file["target"])
                result[name][str(file["step"])] = {
                    "replay": replay_distribution(file["replay"]),
                    "shared_next_states": target_gap(
                        online, target, panel, file["manifest"]["dqn"]["gamma"]
                    ),
                }
    return result


def greedy_episode(env, model, seed, gamma):
    observations, q_values, actions, rewards = [], [], [], []
    tracker = EncounterTracker()
    obs, _ = env.reset(seed=seed)
    tracker.advance(env.state)
    motion = Episode(seed, 0)
    bird_band = False
    speeds = []
    with torch.inference_mode():
        while True:
            q = model(torch.from_numpy(obs[None]))[0].numpy()
            action = int(q.argmax())
            observations.append(obs)
            q_values.append(float(q[action]))
            actions.append(action)
            tracker.observe(env.state, action, q)
            before = env.state
            speeds.append(before["speed"])
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward)
            motion.step(action, False, reward, before, env.state)
            tracker.advance(env.state)
            bird_band |= env.state["speed"] >= 8.5
            if term or trunc:
                break
    episode = {
        "reason": info["end_reason"],
        "frames": len(rewards),
        "bird_band": bird_band,
        "score": env.state["score"],
        "speed_frame_counts": np.histogram(speeds, bins=SPEED_EDGES)[0].tolist(),
        "last_speed": speeds[-1],
        "jump_release_heights": motion.release_heights,
        "jumps": motion.jumps,
        "dives": motion.dives,
        "passed": motion.passed,
        "highest_speed_reached": motion.max_speed,
        "action_counts": motion.selections,
        "key_holds": key_holds(motion.actions),
        "bird_encountered": any(e["kind"] == "pterodactyl" for e in tracker.encounters),
    }
    returns = discounted_returns(rewards, gamma, episode["reason"])
    if returns is None:
        return episode, np.empty((0, 5)), tracker.encounters
    observations = np.stack(observations)
    rows = np.column_stack(
        (q_values, returns, actions, observations[:, 0] * 14, obstacle_kinds(observations))
    )
    return episode, rows, tracker.encounters


def greedy_diagnostics(base, root, metrics, current=MAIN):
    result = {}
    seeds = phase1_seeds()["development"][:8]
    with locked_env() as env:
        for name, (_, decision, _) in metrics.items():
            source = root if name in current else base
            paths = by_step(source / name)
            models = {}
            for step in sorted({decision["selected_step"], 1_000_000}):
                output = root / "diagnostics" / name / f"{step:07d}.json"
                if output.exists():
                    models[str(step)] = load(output)
                    continue
                model, checkpoint = load_weights(paths[step])
                gamma = checkpoint["manifest"]["dqn"]["gamma"]
                episodes, batches, all_events = [], [], []
                for seed in seeds:
                    episode, rows, events = greedy_episode(env, model, seed, gamma)
                    episodes.append(episode)
                    batches.append(rows)
                    all_events.extend(events)
                rows = np.vstack(batches)
                output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    output.with_suffix(".npz"),
                    rows=rows,
                    episode_frames=[e["frames"] for e in episodes],
                    collision=[e["reason"] == "collision" for e in episodes],
                )
                save_json(output.with_name(f"{output.stem}-encounters.json"), all_events)
                models[str(step)] = {
                    "weights_sha256": digest_file(paths[step]),
                    "episodes": episodes,
                    "bird_band_count": sum(e["bird_band"] for e in episodes),
                    "bird_encounter_episode_count": sum(e["bird_encountered"] for e in episodes),
                    "speed_bands": speed_collisions(episodes),
                    "return_error": return_summary(rows),
                    "encounters": encounter_summary(all_events),
                }
                save_json(output, models[str(step)])
            result[name] = models
    return result


def speed_collisions(episodes):
    frames = np.sum([e["speed_frame_counts"] for e in episodes], axis=0)
    collisions = np.histogram(
        [e["last_speed"] for e in episodes if e["reason"] == "collision"], bins=SPEED_EDGES
    )[0]
    return {
        "edges": SPEED_EDGES,
        "frames": frames.tolist(),
        "collisions": collisions.tolist(),
        "collision_per_frame": np.divide(
            collisions, frames, out=np.zeros_like(frames, dtype=float), where=frames > 0
        ).tolist(),
    }


def publish(base, root, destination):
    metrics = {}
    result = {}
    for left, right in PAIRS:
        for source, name in ((base, left), (root, right)):
            metrics[name] = metric_set(source, name)
    for name, (splits, decision, stable) in metrics.items():
        result[name] = {
            "splits": {
                key: [{k: row[k] for k in ("step", "weights_sha256", "summary")} for row in rows]
                for key, rows in splits.items()
            },
            "decision": decision,
            "stability": stable,
        }
        if name in MAIN:
            result[name]["runtime"] = load(root / name / "resources-1000000.json")
    spread = {}
    for names in (tuple(left for left, _ in PAIRS), MAIN):
        measures = {}
        for key in (
            "final_validation_median",
            "selected_validation_median",
            "retention",
            "drawdown",
            "auc_mean_score",
        ):
            values = [metrics[name][2][key] for name in names if metrics[name][2][key] is not None]
            measures[key] = (
                {
                    "runs": len(values),
                    "range": max(values) - min(values),
                    "sample_std": float(np.std(values, ddof=1)),
                }
                if len(values) >= 2
                else {"runs": len(values)}
            )
        spread[names[0].rsplit("-", 1)[0]] = measures
    comparison = {right: score_pairs(metrics[left], metrics[right]) for left, right in PAIRS}
    portfolio = {}
    pairing = load(root / "pairing.json")
    for name in ("smoke", *MAIN):
        files = sorted((root / name).glob("*/*.pt"))
        portfolio[name] = [
            {
                "file": file.relative_to(root).as_posix(),
                "bytes": file.stat().st_size,
                "sha256": digest_file(file),
            }
            for file in files
        ]
        if name in MAIN:
            initial = load_weights(by_step(root / name)[0])[0]
            if tensor_digest(initial.state_dict()) != pairing[name]["initial_tensor_sha256"]:
                raise ValueError(f"saved initial tensors differ for {name}")
            trained_root = root / name / "weights/0010000.pt"
            baseline_root = base / pairing[name]["paired_to"] / "weights/0010000.pt"
            left = tensor_digest(load_weights(baseline_root)[0].state_dict())
            right = tensor_digest(load_weights(trained_root)[0].state_dict())
            if left != right:
                raise ValueError(f"warm-up checkpoint tensors differ for {name}")
            pairing[name]["warmup_tensor_sha256"] = right
    documents = {
        "metrics": {
            "runs": result,
            "paired": comparison,
            "across_runs": spread,
            "final_evaluations": 0,
        },
        "growth": growth(root, metrics),
        "buffers": full_diagnostics(base, root),
        "greedy": greedy_diagnostics(base, root, metrics),
        "exploration": {**exploration_diagnostics(base), **exploration_diagnostics(root, MAIN)},
        "checkpoints": portfolio,
        "smoke": load(root / "smoke.json"),
        "update-benchmark": load(root / "update-benchmark.json"),
        "pairing": pairing,
    }
    for name, data in documents.items():
        save_json(destination / f"{name}.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/phase3"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluate(args.root)
    publish(args.phase2, args.root, args.out)


if __name__ == "__main__":
    main()
