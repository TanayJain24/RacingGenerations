"""The evolution loop.

`Race` couples a RaceSimulation with a batch of neural drivers. `Trainer` owns the
population and runs one Race per generation. It can be advanced step-by-step (so the UI
can render the live race and stay responsive) or a whole generation at a time (headless).
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ai.driver import Drivers
from ai.neural_network import NetworkLayout
from config import Config
from evolution.population import compute_fitness, next_generation
from simulation.environment import CRASHED, FINISHED, STUCK, WRONG_WAY, RaceSimulation
from simulation.tracks import Track, load_track


class Race:
    """A set of genomes driving one simulation. Used for training, replays and comparisons."""

    def __init__(self, track: Track, genomes: np.ndarray, layout: NetworkLayout, cfg: Config,
                 rng: np.random.Generator | None = None):
        self.sim = RaceSimulation(track, len(genomes), cfg, rng)
        self.drivers = Drivers(layout, genomes)
        self.actions = np.zeros((len(genomes), 3))

    def step(self) -> bool:
        """Advance one physics tick. Returns True when the race is over."""
        if self.sim.done:
            return True
        self.actions = self.drivers.act(self.sim.observe())
        self.sim.step(self.actions)
        return self.sim.done

    def run(self) -> None:
        while not self.step():
            pass


@dataclass
class GenerationStats:
    generation: int
    track: str
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    best_lap: float            # nan if nobody finished
    avg_lap: float
    completion_rate: float     # fraction that finished all laps
    crash_rate: float
    stuck_rate: float
    best_progress: float       # fraction of the race distance
    avg_progress: float
    population: int
    mutation_rate: float
    mutation_strength: float
    sim_time: float
    wall_time: float


class Trainer:
    def __init__(self, cfg: Config | None = None, seed: int | None = None):
        self.cfg = cfg or Config()
        self.seed = seed if seed is not None else self.cfg.evolution.seed
        self.rng = np.random.default_rng(self.seed)
        self.track = load_track(self.cfg.race.track, self.cfg.race.track_seed)
        n_inputs = RaceSimulation(self.track, 1, self.cfg).n_inputs
        self.layout = NetworkLayout(n_inputs, tuple(self.cfg.network.hidden), 3)
        self.reset()

    # ---------------------------------------------------------------- control

    def reset(self) -> None:
        """Throw away all progress and start from a random population."""
        self.generation = 1
        self.genomes = self.layout.random_genomes(self.cfg.evolution.population, self.rng)
        self.history: list[GenerationStats] = []
        self.best_genomes: list[np.ndarray] = []   # best genome of each generation
        self.best_fitness_ever = -np.inf
        self.best_genome_ever: np.ndarray | None = None
        self.best_generation_ever = 0
        self.last_fitness: np.ndarray | None = None
        self._start_race()

    def set_track(self, name: str, seed: int = 0) -> None:
        """Switch track; the current generation restarts on the new track."""
        from simulation.tracks import load_track as _load
        self.cfg.race.track = name
        self.cfg.race.track_seed = seed
        self.track = _load(name, seed)
        self._start_race()

    def _start_race(self) -> None:
        self.race = Race(self.track, self.genomes, self.layout, self.cfg, self.rng)
        self._wall_start = time.perf_counter()

    @property
    def sim(self) -> RaceSimulation:
        return self.race.sim

    def step(self, n: int = 1) -> GenerationStats | None:
        """Advance the live race by up to `n` ticks. Returns stats if a generation ended."""
        for _ in range(n):
            if self.race.step():
                return self._end_generation()
        return None

    def run_generation(self) -> GenerationStats:
        """Run the rest of the current generation headless."""
        self.race.run()
        return self._end_generation()

    def run(self, generations: int, callback=None) -> list[GenerationStats]:
        out = []
        for _ in range(generations):
            stats = self.run_generation()
            out.append(stats)
            if callback:
                callback(stats)
        return out

    # -------------------------------------------------------------- evolution

    def _end_generation(self) -> GenerationStats:
        sim, cfg = self.sim, self.cfg
        fitness = compute_fitness(sim, cfg.fitness)
        self.last_fitness = fitness
        stats = self._stats(sim, fitness)
        self.history.append(stats)

        best = int(np.argmax(fitness))
        self.best_genomes.append(self.genomes[best].copy())
        if fitness[best] > self.best_fitness_ever:
            self.best_fitness_ever = float(fitness[best])
            self.best_genome_ever = self.genomes[best].copy()
            self.best_generation_ever = self.generation

        self.genomes = next_generation(self.genomes, fitness, cfg.evolution, self.rng)
        self.generation += 1
        self._start_race()
        return stats

    def _stats(self, sim: RaceSimulation, fitness: np.ndarray) -> GenerationStats:
        finished = sim.status == FINISHED
        laps = sim.finish_times() / max(self.cfg.race.laps, 1)
        race_len = self.cfg.race.laps * sim.track.length
        frac = np.clip(sim.progress / race_len, 0, 1)
        n = len(fitness)
        return GenerationStats(
            generation=self.generation,
            track=sim.track.name,
            best_fitness=float(fitness.max()),
            avg_fitness=float(fitness.mean()),
            median_fitness=float(np.median(fitness)),
            best_lap=float(np.nanmin(sim.best_lap_times())) if finished.any() else float("nan"),
            avg_lap=float(np.nanmean(laps)) if finished.any() else float("nan"),
            completion_rate=float(finished.mean()),
            crash_rate=float((sim.status == CRASHED).mean()),
            stuck_rate=float(np.isin(sim.status, [STUCK, WRONG_WAY]).mean()),
            best_progress=float(frac.max()),
            avg_progress=float(frac.mean()),
            population=n,
            mutation_rate=self.cfg.evolution.mutation_rate,
            mutation_strength=self.cfg.evolution.mutation_strength,
            sim_time=float(sim.time),
            wall_time=time.perf_counter() - self._wall_start,
        )

    # ------------------------------------------------------- replays / compare

    def replay_race(self, genomes: np.ndarray, track: Track | None = None) -> Race:
        """A fresh race of the given genomes (e.g. best of selected generations)."""
        cfg = copy.deepcopy(self.cfg)
        cfg.race.start_jitter = 0.0
        return Race(track or self.track, np.atleast_2d(genomes), self.layout, cfg)

    def best_of(self, generation: int) -> np.ndarray:
        """Best genome of a (1-based) completed generation."""
        return self.best_genomes[generation - 1]

    # ------------------------------------------------------------- save / load

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            genomes=self.genomes,
            best_genomes=np.array(self.best_genomes) if self.best_genomes else np.zeros((0, self.layout.n_params)),
            best_genome_ever=self.best_genome_ever if self.best_genome_ever is not None else np.zeros(0),
            meta=json.dumps({
                "generation": self.generation,
                "seed": self.seed,
                "best_fitness_ever": self.best_fitness_ever,
                "best_generation_ever": self.best_generation_ever,
                "layout": self.layout.sizes,
                "config": self.cfg.to_dict(),
                "history": [asdict(h) for h in self.history],
            }),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trainer":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        t = cls(Config.from_dict(meta["config"]), meta.get("seed"))
        t.genomes = d["genomes"]
        t.best_genomes = list(d["best_genomes"])
        t.best_genome_ever = d["best_genome_ever"] if d["best_genome_ever"].size else None
        t.generation = meta["generation"]
        t.best_fitness_ever = meta["best_fitness_ever"]
        t.best_generation_ever = meta["best_generation_ever"]
        t.history = [GenerationStats(**h) for h in meta["history"]]
        t._start_race()
        return t
