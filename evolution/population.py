"""Fitness evaluation and creation of the next generation."""
from __future__ import annotations

import numpy as np

from config import EvolutionConfig, FitnessConfig
from evolution.crossover import uniform_crossover
from evolution.mutation import gaussian_mutation
from evolution.selection import rank, tournament
from simulation.environment import CRASHED, FINISHED, STUCK, WRONG_WAY, RaceSimulation


def fitness_components(sim: RaceSimulation, f: FitnessConfig) -> dict[str, np.ndarray]:
    """Each named term of the fitness function (already weighted, penalties negative)."""
    race = sim.cfg.race
    steps = np.maximum(sim.alive_steps, 1)
    finished = sim.status == FINISHED
    time_left = np.where(finished, race.max_time - np.nan_to_num(sim.end_time, nan=race.max_time), 0.0)
    progress = np.clip(sim.progress, 0, race.laps * sim.track.length)
    return {
        "progress": f.progress * progress,
        "laps": f.lap_bonus * np.minimum(sim.laps, race.laps),
        "time": f.time_bonus * time_left,
        "speed": f.avg_speed * sim.speed_sum / steps,
        "crash": -f.crash_penalty * (sim.status == CRASHED),
        "stuck": -f.stuck_penalty * np.isin(sim.status, [STUCK, WRONG_WAY]),
        "steering": -f.steering_penalty * sim.steer_change_sum / steps,
        "brake": -f.brake_penalty * sim.brake_sum / steps,
    }


def compute_fitness(sim: RaceSimulation, f: FitnessConfig) -> np.ndarray:
    return sum(fitness_components(sim, f).values())


def next_generation(genomes: np.ndarray, fitness: np.ndarray, cfg: EvolutionConfig,
                    rng: np.random.Generator) -> np.ndarray:
    """Elitism + tournament selection among survivors + crossover + mutation."""
    size = cfg.population
    order = rank(fitness)
    n_elite = min(cfg.elite, size, len(genomes))
    n_survivors = max(n_elite, 2, int(round(cfg.survivor_frac * len(genomes))))
    survivors = order[:n_survivors]

    n_children = size - n_elite
    parents_a = tournament(survivors, fitness, n_children, cfg.tournament, rng)
    parents_b = tournament(survivors, fitness, n_children, cfg.tournament, rng)
    children = genomes[parents_a]
    cross = rng.random(n_children) < cfg.crossover_rate
    if cross.any():
        children[cross] = uniform_crossover(children[cross], genomes[parents_b[cross]], rng)
    children = gaussian_mutation(children, cfg.mutation_rate, cfg.mutation_strength, rng)
    return np.vstack([genomes[order[:n_elite]], children])
