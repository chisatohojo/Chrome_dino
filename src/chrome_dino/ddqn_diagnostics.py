"""Metrics for paired checkpoints, replay buffers, and held-aside trajectories."""

from collections import Counter
from itertools import pairwise

import numpy as np
import torch

from .chromium_observation import KINDS

SPEED_EDGES = (0, 7, 8.5, 10, 13, 15)
DISTANCE_EDGES = (-600, 0, 30, 60, 120, 250, 600)
REWARD_EDGES = (-6, -1, 0, 0.02, 0.03, 0.035, 0.05, 1)
KIND_LABELS = (*KINDS, "none")


def stability(points, selected, final):
    steps = np.array([row["step"] for row in points])
    medians = np.array([row["summary"]["median"] for row in points])
    if len(steps) < 2 or np.any(np.diff(steps) <= 0) or np.any(medians < 0):
        raise ValueError("stability requires an ordered, nonnegative development curve")
    peak = 0
    worst, start, end = 0.0, 0, 0
    for i, score in enumerate(medians):
        if score > medians[peak]:
            peak = i
        elif medians[peak] > 0:
            drop = (medians[peak] - score) / medians[peak]
            if drop > worst:
                worst, start, end = drop, peak, i
    return {
        "maximum_median": float(max(medians)),
        "final_validation_median": final,
        "selected_validation_median": selected,
        "final_minus_selected": final - selected,
        "retention": final / selected if selected else None,
        "drawdown": float(worst),
        "drawdown_from": int(steps[start]),
        "drawdown_to": int(steps[end]),
        "late_development_median": float(np.median(medians[steps >= steps[-1] / 2])),
        "auc_score_transitions": float(np.trapezoid(medians, steps)),
        "auc_mean_score": float(np.trapezoid(medians, steps) / (steps[-1] - steps[0])),
    }


def obstacle_kinds(observations):
    return np.where(observations[:, 9] > 0, observations[:, 15:18].argmax(axis=1), 3)


def distribution(values, edges):
    return {"edges": list(edges), "counts": np.histogram(values, bins=edges)[0].tolist()}


def replay_distribution(snapshot):
    arrays = {key: value.numpy() for key, value in snapshot["arrays"].items()}
    n, cursor = snapshot["size"], snapshot["cursor"]
    obs = arrays["obs"]
    speed = obs[:, 0] * 14
    distance = obs[obs[:, 9] > 0, 10] * 600
    age = (cursor - 1 - np.arange(n)) % n
    return {
        "size": n,
        "speed": distribution(speed, SPEED_EDGES),
        "kind": dict(
            zip(KIND_LABELS, np.bincount(obstacle_kinds(obs), minlength=4).tolist(), strict=True)
        ),
        "distance_visible": distribution(distance, DISTANCE_EDGES),
        "actions": np.bincount(arrays["actions"], minlength=3).tolist(),
        "collision_fraction": float(arrays["terminated"].mean()),
        "truncated_fraction": float(arrays["truncated"].mean()),
        "bird_speed_fraction": float((speed >= 8.5).mean()),
        "initial_speed_fraction": float((speed < 7).mean()),
        "reward": distribution(arrays["rewards"], REWARD_EDGES),
        "age_transitions": distribution(age, (0, 1000, 10_000, 50_000, 100_000, max(200_000, n))),
    }


@torch.inference_mode()
def target_gap(online, target, observations, gamma):
    q_online = online(observations)
    q_target = target(observations)
    action = q_online.argmax(1, keepdim=True)
    dqn = q_target.amax(1)
    double = q_target.gather(1, action).squeeze(1)
    return {
        "next_states": len(dqn),
        "target_max_mean": float(dqn.mean()),
        "double_gather_mean": float(double.mean()),
        "argmax_agreement": float((action == q_target.argmax(1, keepdim=True)).float().mean()),
        "bootstrap_gap_mean": float((dqn - double).mean()),
        "bellman_target_gap_mean": gamma * float((dqn - double).mean()),
        "bootstrap_gap_quantiles": torch.quantile(
            dqn - double, torch.tensor([0.0, 0.5, 0.95, 1.0])
        ).tolist(),
    }


def discounted_returns(rewards, gamma, reason):
    if reason != "collision":
        return None
    values = np.empty(len(rewards), dtype=np.float64)
    total = 0.0
    for t in reversed(range(len(rewards))):
        total = float(rewards[t]) + gamma * total
        values[t] = total
    return values


def errors(values):
    if not len(values):
        return {"frames": 0}
    return {
        "frames": len(values),
        "signed_mean": float(values.mean()),
        "mae": float(np.abs(values).mean()),
        "rmse": float(np.sqrt(np.square(values).mean())),
        "quantiles": np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }


def return_summary(rows):
    if not len(rows):
        return {"overall": {"frames": 0}}
    q, returns, actions, speeds, kinds = rows.T
    values = q - returns
    return {
        "overall": errors(values),
        "action": {
            name: errors(values[actions == i]) for i, name in enumerate(("NOOP", "JUMP", "DUCK"))
        },
        "speed": {
            f"{lo}–{hi}": errors(values[(speeds >= lo) & (speeds < hi)])
            for lo, hi in pairwise(SPEED_EDGES)
        },
        "obstacle": {name: errors(values[kinds == i]) for i, name in enumerate(KIND_LABELS)},
    }


class EncounterTracker:
    """Track visible approaches using an observation-side table of ordered obstacles."""

    def __init__(self):
        self.obstacles = []
        self.encounters = []

    def advance(self, state):
        items = state["obstacles"]
        old = self.obstacles
        cutoff = len(items)
        if items and (not old or items[-1]["x"] > old[-1][0]["x"]):
            cutoff -= 1
        continuing = min(len(old), cutoff)
        for item, event, _ in old[: len(old) - continuing]:
            if event is not None and event["outcome"] == "approach":
                event["outcome"] = "passed"
        self.obstacles = []
        for i, item in enumerate(items):
            previous, event, gap = (
                old[i + len(old) - continuing]
                if i < continuing
                else (
                    None,
                    None,
                    item["x"] - items[i - 1]["x"] - items[i - 1]["width"] if i else None,
                )
            )
            if previous is not None and previous["kind"] != item["kind"]:
                raise ValueError("obstacle tracking lost order")
            if (
                event is not None
                and event["outcome"] == "approach"
                and item["x"] + item["width"] <= state["x"]
            ):
                event["outcome"] = "passed"
            if i == 0 and state["crashed"] and event is not None and event["outcome"] == "approach":
                event["outcome"] = "estimated_collision"
            self.obstacles.append((item, event, gap))

    def observe(self, state, action=None, q=None):
        for i, (item, event, gap) in enumerate(self.obstacles):
            distance = item["x"] - state["x"] - state["width"]
            if item["x"] + item["width"] <= state["x"] or distance > 120:
                continue
            if event is None:
                event = {
                    "kind": item["kind"],
                    "altitude": item["altitude"],
                    "preceding_gap_px": gap,
                    "outcome": "approach",
                    "samples": [],
                }
                self.encounters.append(event)
                self.obstacles[i] = (item, event, gap)
            if q is not None:
                event["samples"].append((action, *map(float, q), state["diving"]))


def encounter_summary(events):
    counts = Counter(event["kind"] for event in events)
    summary = {
        kind: {
            outcome: sum(e["kind"] == kind and e["outcome"] == outcome for e in events)
            for outcome in ("passed", "estimated_collision", "approach")
        }
        for kind in KINDS
    }
    birds = [e for e in events if e["kind"] == "pterodactyl"]
    altitudes = {}
    for altitude in sorted({e["altitude"] for e in birds}):
        group = [e for e in birds if e["altitude"] == altitude]
        samples = np.asarray([s for e in group for s in e["samples"]])
        holds = Counter()
        for e in group:
            held = 0
            for sample in e["samples"]:
                if sample[0] == 1:
                    held += 1
                elif held:
                    holds[held] += 1
                    held = 0
            if held:
                holds[held] += 1
        gaps = [e["preceding_gap_px"] for e in group if e["preceding_gap_px"] is not None]
        passed = sum(e["outcome"] == "passed" for e in group)
        collisions = sum(e["outcome"] == "estimated_collision" for e in group)
        altitudes[str(altitude)] = {
            "encounters": len(group),
            "passed": passed,
            "pass_rate": passed / len(group),
            "estimated_collisions": collisions,
            "estimated_collision_rate": collisions / len(group),
            "unresolved": len(group) - passed - collisions,
            "actions": np.bincount(samples[:, 0].astype(int), minlength=3).tolist(),
            "mean_q": samples[:, 1:4].mean(axis=0).tolist(),
            "jump_hold_ticks": dict(sorted(holds.items())),
            "diving_ticks": int(samples[:, 4].sum()),
            "preceding_gap_count": len(gaps),
            "preceding_gap_mean_px": float(np.mean(gaps)) if gaps else None,
        }
    return {"encounters": dict(counts), "outcomes": summary, "bird_altitudes_px": altitudes}


def resolved_pass_rates(counts):
    summary = {}
    for kind in KINDS:
        passed, collisions, unresolved = (
            counts.get((kind, outcome), 0)
            for outcome in ("passed", "estimated_collision", "approach")
        )
        summary[kind] = {
            "passed": passed,
            "estimated_collisions": collisions,
            "unresolved": unresolved,
            "pass_rate_resolved": passed / (passed + collisions) if passed + collisions else None,
        }
    return summary
