"""Independent exploratory holds with a per-tick exploration target."""

from typing import NamedTuple

import numpy as np


def start_probability(epsilon, low, high):
    length = (low + high) / 2
    return epsilon / (length - (length - 1) * epsilon)


class Decision(NamedTuple):
    action: int
    source: str
    remaining: int
    drawn: int


class ActionHold:
    def __init__(self, slots, low, high, rng, durations):
        self.low, self.high = low, high
        self.rng, self.durations = rng, durations
        self.actions = [0] * slots
        self.remaining = [0] * slots
        self.requested = [0] * slots

    def decide(self, size, epsilon, greedy):
        if epsilon == 0:
            for slot in range(size):
                self.reset(slot)
            return [Decision(int(a), "greedy", 0, 0) for a in greedy(np.arange(size))]
        p = start_probability(epsilon, self.low, self.high)
        free = [i for i in range(size) if not self.remaining[i]]
        starts = self.rng.random(len(free)) < p
        chosen = iter(self.rng.integers(3, size=int(starts.sum())))
        duration = iter(self.durations.integers(self.low, self.high + 1, size=int(starts.sum())))
        drawn = {}
        use_model = []
        for slot, start in zip(free, starts, strict=True):
            if start:
                self.actions[slot] = int(next(chosen))
                self.requested[slot] = self.remaining[slot] = drawn[slot] = int(next(duration))
            else:
                use_model.append(slot)
        best = dict(zip(use_model, greedy(np.asarray(use_model)) if use_model else (), strict=True))
        result = []
        for slot in range(size):
            if self.remaining[slot]:
                self.remaining[slot] -= 1
                result.append(
                    Decision(
                        self.actions[slot],
                        "start" if slot in drawn else "hold",
                        self.remaining[slot],
                        drawn.get(slot, 0),
                    )
                )
            else:
                result.append(Decision(int(best[slot]), "greedy", 0, 0))
        return result

    def reset(self, slot):
        self.actions[slot] = self.remaining[slot] = self.requested[slot] = 0

    def snapshot(self):
        return {
            "actions": self.actions[:],
            "remaining": self.remaining[:],
            "requested": self.requested[:],
            "rng": self.durations.bit_generator.state,
        }

    def restore(self, state):
        self.actions = list(state["actions"])
        self.remaining = list(state["remaining"])
        self.requested = list(state["requested"])
        self.durations.bit_generator.state = state["rng"]
