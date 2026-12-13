"""Summaries for decision intervals, stopped episodes, and saved evaluation points."""

from collections import Counter
from statistics import mean, median

import numpy as np

from .action_hold import ActionHold, start_probability


def decision_summary(rows):
    total = sum(row["step"] - row["start"] for row in rows)
    if not total:
        raise ValueError("no exploration transitions")
    starts = sum(row["starts"] for row in rows)
    continued = sum(row["held"] for row in rows)
    greedy = sum(row["greedy"] for row in rows)
    eligible = sum(row["eligible"] for row in rows)
    if starts + continued + greedy != total or starts + greedy != eligible:
        raise ValueError("invalid exploration counters")
    lengths = {}
    for name in ("drawn", "realized"):
        counts = Counter()
        for row in rows:
            counts.update(row[name])
        lengths[name] = dict(counts)
    return {
        "ticks": total,
        "epsilon": sum(row["epsilon_sum"] for row in rows) / total,
        "start_probability": sum(row["probability_sum"] for row in rows) / eligible
        if eligible
        else None,
        "starts": starts,
        "held_ticks": continued,
        "greedy_ticks": greedy,
        "eligible_ticks": eligible,
        "exploration_fraction": (starts + continued) / total,
        "start_fraction_when_eligible": starts / eligible if eligible else None,
        "greedy_fraction": greedy / total,
        **lengths,
    }


def warmup_summary(rows, cutoff=10_000):
    complete = [r for r in rows if r["kind"] == "episode" and r["step"] <= cutoff]
    active = next(
        r["episodes"] for r in rows if r["kind"] == "warmup_active" and r["step"] == cutoff
    )
    time = [r["episode_steps"] / 60 for r in complete]
    passes = [r["passed"] for r in complete]
    hist = {key: Counter() for key in ("jump", "duck")}
    for episode in complete:
        for key, values in episode["key_holds"].items():
            hist[key].update(values)
    warm = [r for r in rows if r["kind"] == "exploration" and r["step"] <= cutoff]
    speeds = np.sum([r["warm_speed"] for r in warm], axis=0).tolist()
    if (
        sum(speeds) != cutoff
        or sum(r["episode_steps"] for r in complete) + sum(r["steps"] for r in active) != cutoff
    ):
        raise ValueError("warm-up rows do not account for the configured budget")
    events = sum(passes) + sum(r["passed"] for r in active)
    return {
        "episodes": len(complete),
        "pass_counts": [sum(n >= k for n in passes) for k in (1, 2, 3)],
        "pass_rates": [
            sum(n >= k for n in passes) / len(complete) if complete else None for k in (1, 2, 3)
        ],
        "total_passes": events,
        "completed_passes": sum(passes),
        "passes_3plus": sum(max(0, p - 2) for p in passes),
        "passes_per_1000_ticks": events / cutoff * 1000,
        "mean_survival_s": mean(time) if time else None,
        "median_survival_s": median(time) if time else None,
        "survival_s": time,
        "key_hold_ticks_completed": {key: dict(counts) for key, counts in hist.items()},
        "episodes_with_dive": sum(r["dives"] > 0 for r in complete),
        "dives": sum(r["dives"] for r in complete) + sum(r["dives"] for r in active),
        "ongoing": active,
        "speed_edges": [0, 7, 8.5, 13, 15],
        "speed_counts": speeds,
        "speed_fractions": [n / cutoff for n in speeds],
        "exploration": decision_summary(warm),
    }


def first_attainment(points):
    results = {
        str(score): next((r["step"] for r in points if r["summary"]["median"] >= score), None)
        for score in (100, 200, 500, 1000)
    }
    results["first_pass_50_pct"] = next(
        (r["step"] for r in points if r["summary"]["first_pass_rate"] >= 0.5), None
    )
    return results


def fixed_epsilon_study(ticks=3000, slots=128):
    rows = []
    for epsilon in (0.0, 0.05, 0.25, 0.5, 0.75, 1.0):
        explore = ActionHold(slots, 1, 12, np.random.default_rng(27), np.random.default_rng(28))
        starts = held = 0
        lengths = Counter()
        for _ in range(ticks):
            decisions = explore.decide(slots, epsilon, lambda ids: np.zeros(len(ids), dtype=int))
            starts += sum(d.source == "start" for d in decisions)
            held += sum(d.source == "hold" for d in decisions)
            lengths.update(d.drawn for d in decisions if d.drawn)
        rows.append(
            {
                "epsilon": epsilon,
                "start_probability": start_probability(epsilon, 1, 12),
                "starts": starts,
                "continued": held,
                "total": ticks * slots,
                "measured_fraction": (starts + held) / (ticks * slots),
                "drawn": dict(sorted(lengths.items())),
            }
        )
    return rows
