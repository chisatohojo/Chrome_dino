"""Proportional priority sampling with a ring and sum/min/max segment tree."""

from typing import NamedTuple

import numpy as np
import torch

from .dqn import Batch, Replay


class PriorityTree:
    def __init__(self, capacity, alpha):
        if type(capacity) is not int or capacity < 1 or not 0 <= alpha <= 1:
            raise ValueError("invalid priority tree capacity or exponent")
        self.capacity = capacity
        self.alpha = alpha
        self.base = 1 << (capacity - 1).bit_length()
        self.levels = self.base.bit_length() - 1
        self.total = np.zeros(2 * self.base, dtype=np.float64)
        self.minimum = np.full(2 * self.base, np.inf, dtype=np.float64)
        self.maximum = np.zeros(2 * self.base, dtype=np.float64)

    def set_one(self, index, value):
        node = self.base + index
        self.total[node] = value**self.alpha
        self.minimum[node] = self.maximum[node] = value
        while node > 1:
            node //= 2
            left = 2 * node
            self.total[node] = self.total[left] + self.total[left + 1]
            self.minimum[node] = min(self.minimum[left], self.minimum[left + 1])
            self.maximum[node] = max(self.maximum[left], self.maximum[left + 1])

    def set_many(self, indices, raw):
        nodes = self.base + indices
        self.total[nodes] = raw**self.alpha
        self.minimum[nodes] = self.maximum[nodes] = raw
        for _ in range(self.levels):
            nodes //= 2
            left = nodes * 2
            self.total[nodes] = self.total[left] + self.total[left + 1]
            self.minimum[nodes] = np.minimum(self.minimum[left], self.minimum[left + 1])
            self.maximum[nodes] = np.maximum(self.maximum[left], self.maximum[left + 1])

    def locate(self, masses):
        nodes = np.ones(len(masses), dtype=np.intp)
        for _ in range(self.levels):
            left = nodes * 2
            left_mass = self.total[left]
            right = masses >= left_mass
            masses = np.where(right, masses - left_mass, masses)
            nodes = left + right
        return nodes - self.base

    def restore(self, raw, masses):
        self.total.fill(0)
        self.minimum.fill(np.inf)
        self.maximum.fill(0)
        leaves = slice(self.base, self.base + len(raw))
        self.total[leaves] = masses
        self.minimum[leaves] = self.maximum[leaves] = raw
        for count in (self.base >> shift for shift in range(1, self.levels + 1)):
            left = slice(2 * count, 4 * count, 2)
            right = slice(2 * count + 1, 4 * count, 2)
            self.total[count : 2 * count] = self.total[left] + self.total[right]
            self.minimum[count : 2 * count] = np.minimum(self.minimum[left], self.minimum[right])
            self.maximum[count : 2 * count] = np.maximum(self.maximum[left], self.maximum[right])


class PrioritySample(NamedTuple):
    batch: Batch
    indices: np.ndarray
    probabilities: np.ndarray
    weights: torch.Tensor


class PrioritizedReplay(Replay):
    replay_mode = "prioritized"

    def __init__(self, capacity, seed, alpha, epsilon):
        super().__init__(capacity, seed)
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("invalid priority epsilon")
        self.tree = PriorityTree(capacity, alpha)
        self.epsilon = epsilon
        self.evictions = self.fast_evictions = 0

    @property
    def raw_priorities(self):
        return self.tree.maximum[self.tree.base : self.tree.base + self.size]

    def append(self, *transition):
        index = self.cursor
        replacing = self.size == self.capacity
        was_fast = replacing and self.arrays["obs"][index, 0] * 14 >= 8.5
        maximum = float(self.tree.maximum[1]) if self.size else 1.0
        super().append(*transition)
        self.tree.set_one(index, maximum)
        self.evictions += replacing
        self.fast_evictions += int(was_fast)

    def sample(self, count, device="cpu", *, beta=0.0):
        if not 1 <= count <= self.size:
            raise ValueError("batch exceeds available replay")
        if not 0 <= beta <= 1:
            raise ValueError("invalid importance exponent")
        tree = self.tree
        total = tree.total[1]
        masses = np.minimum(self.rng.random(count) * total, np.nextafter(total, 0))
        indices = tree.locate(masses)
        priority_mass = tree.total[tree.base + indices]
        probabilities = priority_mass / total
        weights = ((float(tree.minimum[1]) ** tree.alpha / priority_mass) ** beta).astype(
            np.float32
        )
        if np.any(indices >= self.size) or not np.all(probabilities > 0):
            raise ValueError("priority tree selected an inactive transition")
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("invalid importance weights")
        batch = Batch(
            *(torch.from_numpy(values[indices]).to(device) for values in self.arrays.values())
        )
        return PrioritySample(batch, indices, probabilities, torch.from_numpy(weights).to(device))

    def update_priorities(self, indices, errors):
        indices, errors = np.asarray(indices), np.asarray(errors, dtype=np.float64)
        if (
            indices.ndim != 1
            or not np.issubdtype(indices.dtype, np.integer)
            or indices.shape != errors.shape
            or not len(indices)
            or np.any(indices < 0)
            or np.any(indices >= self.size)
        ):
            raise ValueError("invalid replay priority indices")
        raw = np.abs(errors) + self.epsilon
        if (
            not np.isfinite(raw).all()
            or np.any(raw <= 0)
            or raw.max() > np.finfo(np.float64).max / self.capacity
        ):
            raise ValueError("invalid new replay priority")
        slots, inverse = np.unique(indices, return_inverse=True)
        maximum = np.zeros(len(slots), dtype=np.float64)
        np.maximum.at(maximum, inverse, raw)
        self.tree.set_many(slots, maximum)

    def snapshot(self):
        return {
            **super().snapshot(),
            "replay_mode": "prioritized",
            "priority_alpha": self.tree.alpha,
            "priority_epsilon": self.epsilon,
            "priorities": torch.from_numpy(self.raw_priorities.copy()),
            "masses": torch.from_numpy(
                self.tree.total[self.tree.base : self.tree.base + self.size].copy()
            ),
            "evictions": self.evictions,
            "fast_evictions": self.fast_evictions,
        }

    def restore(self, snapshot):
        if (
            snapshot.get("replay_mode"),
            snapshot.get("priority_alpha"),
            snapshot.get("priority_epsilon"),
        ) != ("prioritized", self.tree.alpha, self.epsilon):
            raise ValueError("priority replay settings mismatch")
        raw = snapshot["priorities"].cpu().numpy()
        masses = snapshot["masses"].cpu().numpy()
        if (
            raw.shape != (snapshot["size"],)
            or not np.isfinite(raw).all()
            or np.any(raw <= 0)
            or np.any(raw > np.finfo(np.float64).max / self.capacity)
        ):
            raise ValueError("invalid stored priorities")
        if masses.shape != raw.shape or not np.allclose(
            masses, raw**self.tree.alpha, rtol=1e-14, atol=0
        ):
            raise ValueError("invalid stored priority masses")
        super().restore(snapshot)
        self.tree.restore(raw, masses)
        self.evictions, self.fast_evictions = snapshot["evictions"], snapshot["fast_evictions"]


def sampled_details(replay, draw, beta):
    slots = draw.indices
    obs = replay.arrays["obs"][slots]
    return {
        "beta": beta,
        "index_count": len(np.unique(slots)),
        "speed": (obs[:, 0] * 14).tolist(),
        "kind": np.where(obs[:, 9] > 0, obs[:, 15:18].argmax(axis=1), 3).tolist(),
        "distance": (obs[:, 10] * 600).tolist(),
        "actions": draw.batch.actions.cpu().tolist(),
        "terminated": draw.batch.terminated.cpu().tolist(),
        "reward": draw.batch.rewards.cpu().tolist(),
        "age": ((replay.cursor - 1 - slots) % replay.size).tolist(),
        "weights": draw.weights.cpu().tolist(),
        "priority": replay.raw_priorities[slots].tolist(),
        "probability": draw.probabilities.tolist(),
    }


def tree_summary(replay):
    raw = replay.raw_priorities
    probabilities = (
        replay.tree.total[replay.tree.base : replay.tree.base + replay.size] / replay.tree.total[1]
    )
    fast = replay.arrays["obs"][: replay.size, 0] * 14 >= 8.5
    ordered = np.sort(probabilities)
    return {
        "size": replay.size,
        "priority_quantiles": np.quantile(raw, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        "probability_quantiles": np.quantile(
            probabilities, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]
        ).tolist(),
        "top_1pct_mass": float(ordered[-int(np.ceil(replay.size * 0.01)) :].sum()),
        "top_10pct_mass": float(ordered[-int(np.ceil(replay.size * 0.1)) :].sum()),
        "fast_occupancy": float(fast.mean()),
        "fast_probability": float(probabilities[fast].sum()),
        "evicted": replay.evictions,
        "fast_evicted": replay.fast_evictions,
    }
