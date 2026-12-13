"""NEAT-Python 2.0.0 integration and data-only topology serialization."""

import math
import random
from contextlib import contextmanager
from importlib.metadata import version
from itertools import count
from time import perf_counter

import neat
import numpy as np
from neat.genes import DefaultConnectionGene, DefaultNodeGene
from neat.innovation import InnovationTracker
from neat.reporting import ReporterSet
from neat.species import Species

LIBRARY_VERSION = "2.0.0"
INPUTS = tuple(range(-1, -28, -1))
OUTPUTS = (0, 1, 2)


class ObservedGenome(neat.DefaultGenome):
    def configure_crossover(self, genome1, genome2, config):
        self.different_parent_topologies = topology(genome1) != topology(genome2)
        super().configure_crossover(genome1, genome2, config)

    def mutate(self, config):
        before_nodes, before_edges = topology(self)
        super().mutate(config)
        after_nodes, after_edges = topology(self)
        before_keys, after_keys = set(before_edges), set(after_edges)
        self.structural_changes = {
            "nodes_added": sorted(after_nodes - before_nodes),
            "nodes_removed": sorted(before_nodes - after_nodes),
            "connections_added": [list(key) for key in sorted(after_keys - before_keys)],
            "connections_removed": [list(key) for key in sorted(before_keys - after_keys)],
            "connections_toggled": [
                list(key)
                for key in sorted(before_keys & after_keys)
                if before_edges[key] != after_edges[key]
            ],
        }


def topology(genome):
    return set(genome.nodes), {key: gene.enabled for key, gene in genome.connections.items()}


def config_from(path, population):
    if version("neat-python") != LIBRARY_VERSION:
        raise ValueError(f"NEAT-Python {LIBRARY_VERSION} is required")
    config = neat.Config(
        ObservedGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(path),
    )
    config.pop_size = population
    return config


@contextmanager
def isolated_random(state):
    previous = random.getstate()
    random.setstate(state)
    try:
        yield
    finally:
        random.setstate(previous)


def genome_data(genome):
    nodes = [
        {
            "id": gene.key,
            "bias": gene.bias,
            "activation": gene.activation,
            "aggregation": gene.aggregation,
            "response": gene.response,
            "time_constant": gene.time_constant,
        }
        for gene in genome.nodes.values()
    ]
    connections = [
        {
            "source": gene.key[0],
            "target": gene.key[1],
            "enabled": gene.enabled,
            "weight": gene.weight,
            "innovation": gene.innovation,
        }
        for gene in genome.connections.values()
    ]
    return {
        "inputs": list(INPUTS),
        "outputs": list(OUTPUTS),
        "nodes": nodes,
        "connections": connections,
    }


def genome_from_data(uid, data):
    genome = ObservedGenome(uid)
    for row in data["nodes"]:
        node = DefaultNodeGene(row["id"])
        node.bias, node.activation = row["bias"], row["activation"]
        node.aggregation, node.response = row["aggregation"], row["response"]
        node.time_constant = row["time_constant"]
        genome.nodes[node.key] = node
    for row in data["connections"]:
        key = row["source"], row["target"]
        connection = DefaultConnectionGene(key, row["innovation"])
        connection.weight, connection.enabled = row["weight"], row["enabled"]
        genome.connections[key] = connection
    return genome


class NeatPolicy:
    def __init__(self, genome, config):
        self.network = neat.nn.FeedForwardNetwork.create(genome, config)
        self.node_ids = (*INPUTS, *genome.nodes)
        self.calls = 0
        self.sample_seconds = 0.0
        self.samples = 0
        self.depths = {node: 0 for node in INPUTS}
        for node, _, _, _, _, links in self.network.node_evals:
            self.depths[node] = 1 + max((self.depths[source] for source, _ in links), default=-1)
        if not all(math.isfinite(gene.weight) for gene in genome.connections.values()) or not all(
            math.isfinite(gene.bias) for gene in genome.nodes.values()
        ):
            raise ValueError("non-finite NEAT genes")

    def scores(self, observation):
        return self.network.activate(observation.tolist())

    def act(self, observation):
        scores = self.scores(observation)
        return max(range(3), key=scores.__getitem__)

    def measured_action(self, observation):
        self.calls += 1
        if self.calls % 64 == 1:
            started = perf_counter()
            action = self.act(observation)
            self.sample_seconds += perf_counter() - started
            self.samples += 1
            return action
        return self.act(observation)

    def trace(self, observation):
        scores = self.scores(observation)
        return {str(node): self.network.values.get(node) for node in self.node_ids}, scores

    def structure(self, genome):
        return {
            "hidden": len(genome.nodes) - len(OUTPUTS),
            "enabled": sum(gene.enabled for gene in genome.connections.values()),
            "disabled": sum(not gene.enabled for gene in genome.connections.values()),
            "depth": max((self.depths.get(node, 0) for node in OUTPUTS), default=0),
            "contributing_hidden": len(set(self.depths) - set(INPUTS) - set(OUTPUTS)),
            "evaluated_connections": sum(
                len(evaluation[-1]) for evaluation in self.network.node_evals
            ),
        }


def distribution(values):
    return np.quantile(values, (0, 0.25, 0.5, 0.75, 1)).tolist() if values else []


def population_diagnostics(population, policies, panel):
    actions = np.array([[policy.act(obs) for obs in panel] for policy in policies.values()])
    left, right = np.triu_indices(len(actions), 1)
    return {
        "action_disagreement": float((actions[left] != actions[right]).mean()),
        "weights_min_q1_median_q3_max": distribution(
            [gene.weight for genome in population.values() for gene in genome.connections.values()]
        ),
        "bias_min_q1_median_q3_max": distribution(
            [gene.bias for genome in population.values() for gene in genome.nodes.values()]
        ),
    }


def checkpoint_counter(owner, attr):
    counter = getattr(owner, attr)
    if counter is None:
        return None
    value = next(counter)
    setattr(owner, attr, count(value))
    return value


def save_population(population, rng):
    reproduction = population.reproduction
    config = population.config.genome_config
    species = population.species
    return {
        "generation": population.generation,
        "rng": rng,
        "genomes": {
            uid: {
                "fitness": genome.fitness,
                "graph": genome_data(genome),
                "mutation": getattr(genome, "structural_changes", {}),
                "different_parent_topologies": getattr(
                    genome, "different_parent_topologies", False
                ),
            }
            for uid, genome in population.population.items()
        },
        "ancestry": reproduction.ancestors.copy(),
        "genome_index": checkpoint_counter(reproduction, "genome_indexer"),
        "node_index": checkpoint_counter(config, "node_indexer"),
        "species_index": checkpoint_counter(species, "indexer"),
        "innovation": reproduction.innovation_tracker.__getstate__(),
        "species": {
            uid: {
                "created": item.created,
                "last_improved": item.last_improved,
                "representative": item.representative.key,
                "members": list(item.members),
                "fitness": item.fitness,
                "adjusted_fitness": item.adjusted_fitness,
                "fitness_history": item.fitness_history.copy(),
            }
            for uid, item in species.species.items()
        },
    }


def restore_population(config, record):
    genomes = {}
    for uid, row in record["genomes"].items():
        genome = genome_from_data(uid, row["graph"])
        genome.fitness = row["fitness"]
        genome.structural_changes = row["mutation"]
        genome.different_parent_topologies = row["different_parent_topologies"]
        genomes[uid] = genome
    species = config.species_set_type(config.species_set_config, ReporterSet())
    species.indexer = count(record["species_index"])
    for uid, row in record["species"].items():
        item = Species(uid, row["created"])
        item.last_improved = row["last_improved"]
        item.update(genomes[row["representative"]], {key: genomes[key] for key in row["members"]})
        item.fitness = row["fitness"]
        item.adjusted_fitness = row["adjusted_fitness"]
        item.fitness_history = row["fitness_history"].copy()
        species.species[uid] = item
        species.genome_to_species.update(dict.fromkeys(item.members, uid))
    with isolated_random(record["rng"]):
        population = neat.Population(config, initial_state=(genomes, species, record["generation"]))
    reproduction = population.reproduction
    reproduction.ancestors = record["ancestry"].copy()
    reproduction.genome_indexer = count(record["genome_index"])
    tracker = InnovationTracker()
    tracker.__setstate__(record["innovation"])
    reproduction.innovation_tracker = tracker
    config.genome_config.innovation_tracker = tracker
    index = record["node_index"]
    config.genome_config.node_indexer = None if index is None else count(index)
    return population


def advance_population(population):
    config = population.config
    old_species = set(population.species.species)
    generation = population.generation
    population.population = population.reproduction.reproduce(
        config, population.species, config.pop_size, generation
    )
    if len(population.population) != config.pop_size:
        raise RuntimeError("NEAT did not preserve the requested population")
    kept_species = set(population.species.species)
    population.generation += 1
    population.species.speciate(config, population.population, population.generation)
    new_species = set(population.species.species)
    return {
        "species_births": sorted(new_species - old_species),
        "species_stagnant": sorted(old_species - kept_species),
        "species_disappeared": sorted(old_species - new_species),
    }
