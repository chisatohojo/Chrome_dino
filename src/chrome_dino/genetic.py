"""Fixed-topology neural policy and mutation-only genetic operators."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

LAYERS = ((27, 64), (64, 64), (64, 3))
GENES = sum((inputs + 1) * units for inputs, units in LAYERS)


@dataclass(frozen=True)
class GeneticConfig:
    population: int = 32
    elite: int = 2
    parents: int = 8
    offspring: int = 28
    immigrants: int = 2
    sigma: float = 0.02
    courses: int = 2
    max_steps: int = 9000
    budget: int = 2_000_000
    interval: int = 25_000

    def __post_init__(self):
        if any(
            type(n) is not int or n < 1
            for n in (
                self.population,
                self.elite,
                self.parents,
                self.offspring,
                self.immigrants,
                self.courses,
                self.max_steps,
                self.budget,
                self.interval,
            )
        ):
            raise ValueError("GA settings require positive integer counts")
        if (
            self.elite + self.offspring + self.immigrants != self.population
            or not self.elite <= self.parents <= self.population
        ):
            raise ValueError("inconsistent population sizes")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("mutation sigma must be finite and positive")

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as stream:
            return cls(**tomllib.load(stream)["ga"])


def gene_hash(genes):
    return hashlib.sha256(genes.astype("<f4", copy=False).tobytes()).hexdigest()


def tensor_layers(genes):
    if genes.shape != (GENES,) or genes.dtype != np.float32 or not np.isfinite(genes).all():
        raise ValueError("expected a finite 6147-element float32 genome")
    offset = 0
    result = []
    for inputs, units in LAYERS:
        end = offset + inputs * units
        result.append((genes[offset:end].reshape(units, inputs), genes[end : end + units]))
        offset = end + units
    return result


def torch_weights(genes):
    return {
        f"{layer}.{param}": torch.from_numpy(value.copy())
        for layer, pair in zip(("first", "second", "output"), tensor_layers(genes), strict=True)
        for param, value in zip(("weight", "bias"), pair, strict=True)
    }


def genes_from_weights(weights):
    return np.concatenate(
        [
            weights[f"{layer}.{param}"].detach().cpu().numpy().ravel()
            for layer in ("first", "second", "output")
            for param in ("weight", "bias")
        ]
    )


class GeneticPolicy:
    """Single-observation CPU kernels used in training, evaluation, and replay."""

    def __init__(self, genes):
        self.layers = tensor_layers(genes)

    def forward(self, observation):
        (w1, b1), (w2, b2), (w3, b3) = self.layers
        first = np.maximum(w1 @ observation + b1, 0)
        second = np.maximum(w2 @ first + b2, 0)
        return first, second, w3 @ second + b3

    def act(self, observation):
        return int(self.forward(observation)[-1].argmax())

    def activations(self, observations):
        rows = [self.forward(obs) for obs in observations.detach().cpu().numpy()]
        return tuple(torch.from_numpy(np.stack(layer)) for layer in zip(*rows, strict=True))

    def __call__(self, observations):
        return self.activations(observations)[-1]


def randomized(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            rng.uniform(-(inputs**-0.5), inputs**-0.5, (inputs + 1) * units).astype(np.float32)
            for inputs, units in LAYERS
        ]
    )


def individual(uid, parent, origin, seed, genome):
    return {
        "id": uid,
        "parent_id": parent,
        "origin": origin,
        "seed": seed,
        "sha256": gene_hash(genome),
    }


def initial_population(config, rng):
    genes, rows = [], []
    for i in range(config.population):
        seed = int(rng.bit_generator.random_raw())
        genome = randomized(seed)
        genes.append(genome)
        rows.append(individual(i, None, "initial", seed, genome))
    return np.stack(genes), rows


def rank_population(population, episodes, courses):
    by_index = [[] for _ in population]
    for row in episodes:
        by_index[row["individual_index"]].append(row)
    if any(
        {r["course"] for r in rows} != set(range(courses)) or len(rows) != courses
        for rows in by_index
    ):
        raise ValueError("selection requires a complete generation")
    ranked = []
    for idx, row in enumerate(population):
        trial = sorted(by_index[idx], key=lambda e: e["course"])
        ranked.append(
            {
                **row,
                "index": idx,
                "fitness": float(np.mean([r["distance"] for r in trial])),
                "mean_steps": float(np.mean([r["steps"] for r in trial])),
            }
        )
    ranked.sort(key=lambda row: (-row["fitness"], -row["mean_steps"], row["id"]))
    return ranked


def breed(config, generation, genes, ranked, streams):
    genome_list = [genes[row["index"]] for row in ranked[: config.elite]]
    population = [
        {key: row[key] for key in ("id", "parent_id", "origin", "seed", "sha256")}
        for row in ranked[: config.elite]
    ]
    for i in range(config.offspring):
        parent = ranked[int(streams["parents"].integers(config.parents))]
        seed = int(streams["mutation"].bit_generator.random_raw())
        noise = np.random.default_rng(seed).normal(0, config.sigma, GENES).astype(np.float32)
        genome = genes[parent["index"]] + noise
        if not np.isfinite(genome).all():
            raise ValueError("non-finite mutated genome")
        population.append(
            individual(
                generation * config.population + config.elite + i,
                parent["id"],
                "mutation",
                seed,
                genome,
            )
        )
        genome_list.append(genome)
    for i in range(config.immigrants):
        seed = int(streams["immigrants"].bit_generator.random_raw())
        genome = randomized(seed)
        population.append(
            individual(
                generation * config.population + config.elite + config.offspring + i,
                None,
                "immigrant",
                seed,
                genome,
            )
        )
        genome_list.append(genome)
    return np.stack(genome_list), population


def diversity(genes, panel):
    centered = genes.astype(np.float64) - genes.mean(axis=0, dtype=np.float64)
    variance = float(np.mean(np.square(centered)))
    difference = genes[:, None, :] - genes[None, :, :]
    distances = np.linalg.norm(difference[np.triu_indices(len(genes), k=1)], axis=1)
    outputs = np.stack(
        [[GeneticPolicy(genome).forward(obs)[-1] for obs in panel] for genome in genes]
    )
    actions = outputs.argmax(-1)
    left, right = np.triu_indices(len(genes), k=1)
    return {
        "gene_variance": variance,
        "mean_pairwise_l2": float(distances.mean()),
        "output_variance": float(outputs.var(axis=0).mean()),
        "action_disagreement": float((actions[left] != actions[right]).mean()),
    }
