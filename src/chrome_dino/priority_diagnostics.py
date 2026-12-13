"""Aggregate observed PER draws separately from the probability mass of the ring."""

import numpy as np

from .ddqn_diagnostics import DISTANCE_EDGES, KIND_LABELS, REWARD_EDGES, SPEED_EDGES, distribution
from .discount_diagnostics import distribution as describe


def summarize_draws(rows):
    if not rows:
        return {"batches": 0, "draws": 0}
    samples = [row["priority_sample"] for row in rows]
    data = {
        field: np.asarray([value for draw in samples for value in draw[field]])
        for field in (
            "speed",
            "kind",
            "distance",
            "actions",
            "terminated",
            "reward",
            "age",
            "weights",
            "priority",
            "probability",
        )
    }
    fast = data["speed"] >= 8.5
    weights = data["weights"]
    visible = data["kind"] != 3
    ess = [sum(d["weights"]) ** 2 / sum(w**2 for w in d["weights"]) for d in samples]
    distances = data["distance"][visible]
    return {
        "batches": len(samples),
        "draws": len(weights),
        "fast_draw_fraction": float(fast.mean()),
        "fast_weighted_fraction": float(weights[fast].sum() / weights.sum()),
        "speed": distribution(data["speed"], SPEED_EDGES),
        "weighted_speed": np.histogram(data["speed"], bins=SPEED_EDGES, weights=weights)[
            0
        ].tolist(),
        "obstacle": dict(
            zip(KIND_LABELS, np.bincount(data["kind"], minlength=4).tolist(), strict=True)
        ),
        "distance_visible": distribution(distances, DISTANCE_EDGES),
        "actions": np.bincount(data["actions"], minlength=3).tolist(),
        "collision_fraction": float(data["terminated"].mean()),
        "reward": distribution(data["reward"], REWARD_EDGES),
        "age": describe(data["age"]),
        "age_histogram": distribution(data["age"], [0, 1000, 10000, 50000, 100000, 200000]),
        "priority": describe(data["priority"]),
        "probability": describe(data["probability"]),
        "weight": describe(weights),
        "abs_td_error": describe(np.abs([value for row in rows for value in row["td_error"]])),
        "ess": describe(ess),
        "unique_per_batch": describe([d["index_count"] for d in samples]),
        "repeated_draws": len(weights) - sum(d["index_count"] for d in samples),
        "beta_range": [samples[0]["beta"], samples[-1]["beta"]],
    }


def priority_intervals(events):
    draws = [r for r in events if r["kind"] == "update" and "priority_sample" in r]
    windows = {}
    previous = 0
    for point in (r for r in events if r["kind"] == "priority_population"):
        step = point["step"]
        windows[str(step)] = {
            "since_step": previous,
            "population": {k: v for k, v in point.items() if k not in ("step", "kind")},
            "sample": summarize_draws([row for row in draws if previous < row["step"] <= step]),
        }
        previous = step
    return {"windows": windows, "whole": summarize_draws(draws)}


def drawdown_context(points, run):
    scores = {r["step"]: r["summary"] for r in run["splits"]["development8"]}
    stable = run["stability"]
    evidence = []
    for label, step in (
        ("peak", stable["drawdown_from"]),
        ("trough", stable["drawdown_to"]),
        ("final", 1_000_000),
    ):
        row = points["windows"].get(str(step))
        if row is not None:
            pop, drawn = row["population"], row["sample"]
            evidence.append(
                {
                    "point": label,
                    "step": step,
                    "development_median": scores[step]["median"],
                    "bird_band_rate": scores[step].get("bird_band_rate"),
                    "fast_occupancy": pop["fast_occupancy"],
                    "fast_probability": pop["fast_probability"],
                    "fast_evicted": pop["fast_evicted"],
                    "fast_draw_fraction": drawn.get("fast_draw_fraction"),
                    "fast_weighted_fraction": drawn.get("fast_weighted_fraction"),
                }
            )
    return evidence
