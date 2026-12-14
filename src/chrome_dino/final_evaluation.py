"""Seed-blind Phase 6 episode records, native diagnostics and paired statistics."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from statistics import mean
from time import perf_counter

import numpy as np

from .chromium_browser import FPS
from .ddqn_diagnostics import EncounterTracker, resolved_pass_rates
from .dqn_training import Episode
from .evaluation import aggregate

PROTOCOL = "phase6-final-v1"
LIMIT = 18_000
COUNT = 128
BOOTSTRAP_SEED = 6170626
BOOTSTRAP_DRAWS = 10_000
SPEED_BANDS = ("<7", "7–8.5", "8.5–10", "10–13", "13+")
LIGHT = ("day", "night")
SCORE_LEVELS = (500, 1000, 2000, 3000)
PASS_LEVELS = (1, 2, 3, 5, 10)


def speed_band(speed):
    return (speed >= 7) + (speed >= 8.5) + (speed >= 10) + (speed >= 13)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def unique_policies(candidates):
    """Freeze the evaluation identity independently of the role and budget labels."""
    policies = {}
    seen_labels = set()
    for candidate in candidates:
        label = candidate["id"]
        if label in seen_labels:
            raise ValueError("duplicate candidate label")
        seen_labels.add(label)
        identity = {k: candidate[k] for k in ("sha256", "observation", "inference", "evaluation")}
        key = fingerprint(identity)
        representative = policies.setdefault(key, label)
        candidate.update(policy=key, representative=representative)
    return policies


@contextmanager
def ledger(path, commitment):
    database = sqlite3.connect(path)
    try:
        with database:
            database.execute("CREATE TABLE IF NOT EXISTS freeze (digest TEXT PRIMARY KEY)")
            database.execute(
                "CREATE TABLE IF NOT EXISTS episodes ("
                "policy TEXT, course INTEGER CHECK (course BETWEEN 0 AND 127), "
                "data TEXT NOT NULL, PRIMARY KEY(policy, course))"
            )
            found = database.execute("SELECT digest FROM freeze").fetchall()
            if not found:
                database.execute("INSERT INTO freeze VALUES (?)", (commitment,))
            elif found != [(commitment,)]:
                raise ValueError("episode ledger belongs to another freeze")
        yield database
    finally:
        database.close()


def written_courses(database, policy):
    return {
        index
        for (index,) in database.execute("SELECT course FROM episodes WHERE policy=?", (policy,))
    }


def commit_episode(database, policy, index, record):
    if not 0 <= index < COUNT or record["course"] != course_id(index):
        raise ValueError("course receipt does not match the holdout slot")
    with database:
        database.execute(
            "INSERT INTO episodes VALUES (?, ?, ?)",
            (policy, index, json.dumps(record, separators=(",", ":"), allow_nan=False)),
        )


def policy_rows(database, policy):
    return [
        json.loads(row)
        for (row,) in database.execute(
            "SELECT data FROM episodes WHERE policy=? ORDER BY course", (policy,)
        )
    ]


def course_id(index):
    return f"F{index + 1:03d}"


class EpisodeMetrics:
    def __init__(self, index, initial):
        self.index = index
        self.episode = Episode(0, index)
        self.obstacles = EncounterTracker()
        self.obstacles.advance(initial)
        self.speed = [0] * len(SPEED_BANDS)
        self.light = [0] * len(LIGHT)
        self.first_night = None
        self.started = perf_counter()

    def step(self, action, reward, before, state):
        self.episode.step(action, False, reward, before, state)
        self.speed[speed_band(state["speed"])] += 1
        self.light[int(state["night"])] += 1
        if state["night"] and self.first_night is None:
            self.first_night = state["tick"]
        count = len(self.obstacles.encounters)
        self.obstacles.observe(before)
        for event in self.obstacles.encounters[count:]:
            event.update(speed=speed_band(before["speed"]), night=before["night"])
        self.obstacles.advance(state)

    def finish(self, state, reason):
        ep = self.episode
        if reason not in ("collision", "step_limit") or (
            reason == "step_limit" and state["tick"] != LIMIT
        ):
            raise ValueError("invalid endpoint for the frozen final protocol")
        if state["tick"] != len(ep.actions) or state["tick"] > LIMIT:
            raise ValueError("native tick count differs from action history")
        counts = Counter(
            (e["kind"], e["altitude"], e["speed"], e["night"], e["outcome"])
            for e in self.obstacles.encounters
        )
        collision = reason == "collision"
        return {
            "course": course_id(self.index),
            "score": ep.score,
            "steps": state["tick"],
            "reward": ep.reward,
            "reason": reason,
            "seconds": perf_counter() - self.started,
            "action_counts": ep.selections,
            "jumps": ep.jumps,
            "ducks": ep.ducks,
            "passed": ep.passed,
            "reached_maximum_speed": ep.max_speed,
            "collision_estimate": (
                state["obstacles"][0]["kind"] if state["obstacles"] else "unknown"
            )
            if collision
            else None,
            "encounters": [[*key, count] for key, count in sorted(counts.items())],
            "speed_ticks": self.speed,
            "light_ticks": self.light,
            "first_night": self.first_night,
            "night_collision": collision and state["night"],
            "action_sha256": hashlib.sha256(bytes(ep.actions)).hexdigest(),
            "actions": "".join(map(str, ep.actions)),
        }


def rate(count, total):
    return count / total if total else None


def avoidance(events):
    passed = events["passed"]
    collisions = events["estimated_collision"]
    return {
        "encounters": sum(events.values()),
        "passed": passed,
        "estimated_collisions": collisions,
        "unresolved": events["approach"],
        "pass_rate_resolved": rate(passed, passed + collisions),
    }


def summarize(rows):
    result = aggregate(rows)
    scores = np.array([row["score"] for row in rows])
    events = Counter()
    for row in rows:
        for kind, height, band, night, outcome, count in row["encounters"]:
            events[kind, height, band, night, outcome] += count
    by_kind, by_speed, by_light, by_altitude = Counter(), {}, {}, {}
    for band in range(len(SPEED_BANDS)):
        by_speed[band] = Counter()
    for light in (False, True):
        by_light[light] = Counter()
    for (kind, height, band, night, outcome), count in events.items():
        by_kind[kind, outcome] += count
        by_speed[band][outcome] += count
        by_light[night][outcome] += count
        if kind == "pterodactyl":
            by_altitude.setdefault(height, Counter())[outcome] += count
    steps = sum(row["steps"] for row in rows)
    night_reached = [row for row in rows if row["first_night"] is not None]
    n_collision = sum(row["night_collision"] for row in rows)
    d_collision = sum(row["reason"] == "collision" for row in rows) - n_collision
    speed = {
        band: {
            **avoidance(by_speed[i]),
            "seconds": sum(row["speed_ticks"][i] for row in rows) / FPS,
        }
        for i, band in enumerate(SPEED_BANDS)
    }
    light = {}
    for i, name in enumerate(LIGHT):
        ticks = sum(row["light_ticks"][i] for row in rows)
        collisions = (d_collision, n_collision)[i]
        light[name] = {
            **avoidance(by_light[bool(i)]),
            "seconds": ticks / FPS,
            "collisions": collisions,
            "collisions_per_minute": rate(collisions * 60 * FPS, ticks),
        }
    result.update(
        steps=steps,
        percentiles=dict(
            zip(
                ("5", "10", "25", "75", "90", "95"),
                np.percentile(scores, (5, 10, 25, 75, 90, 95)).tolist(),
                strict=True,
            )
        ),
        score_rates={str(level): float((scores >= level).mean()) for level in SCORE_LEVELS},
        streak_rates={
            str(level): mean(row["passed"] >= level for row in rows) for level in PASS_LEVELS
        },
        obstacles={
            kind: {
                "encounters": sum(count for (k, _), count in by_kind.items() if k == kind),
                **values,
            }
            for kind, values in resolved_pass_rates(by_kind).items()
        },
        bird_altitudes={
            str(height): avoidance(hist) for height, hist in sorted(by_altitude.items())
        },
        speed_bands=speed,
        speed_8_5_rate=mean(sum(row["speed_ticks"][2:]) > 0 for row in rows),
        fast_seconds=sum(record["seconds"] for record in list(speed.values())[2:]),
        top_speed_survival_s=sum(row["speed_ticks"][-1] for row in rows) / FPS,
        light=light,
        night_reach_rate=len(night_reached) / len(rows),
        first_night_before_mean_s=(
            mean((row["first_night"] - 1) / FPS for row in night_reached) if night_reached else None
        ),
        first_night_after_mean_s=(
            mean((row["steps"] - row["first_night"] + 1) / FPS for row in night_reached)
            if night_reached
            else None
        ),
    )
    return result


def bootstrap_indices(count=COUNT, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    return np.random.default_rng(seed).integers(count, size=(draws, count))


def paired(left, right, indices):
    if not left or [row["course"] for row in left] != [row["course"] for row in right]:
        raise ValueError("paired rows must have the same ordered course identifiers")
    delta = np.array([b["score"] - a["score"] for a, b in zip(left, right, strict=True)])
    samples = delta[indices]
    return {
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "deltas": delta.tolist(),
        "mean_95": np.percentile(samples.mean(axis=1), (2.5, 97.5)).tolist(),
        "median_95": np.percentile(np.median(samples, axis=1), (2.5, 97.5)).tolist(),
    }
