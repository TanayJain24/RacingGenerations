"""The evolution loop.

`Race` couples a RaceSimulation with a batch of neural drivers. `Trainer` owns the
population and runs one Race per generation. It can be advanced step-by-step (so the UI
can render the live race and stay responsive) or a whole generation at a time (headless).
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ai.driver import Drivers
from ai.neural_network import NetworkLayout
from config import Config
from evolution.population import RANDOM, fitness_components, next_generation_with_lineage
from simulation.environment import CRASHED, FINISHED, STUCK, WRONG_WAY, RaceSimulation
from simulation.tracks import Track, load_track


def _f32(genomes: np.ndarray) -> np.ndarray:
    """Round genomes to float32 precision so stored generations replay bit-for-bit."""
    return genomes.astype(np.float32).astype(np.float64)


def _unknown_lineage(n: int) -> dict[str, np.ndarray]:
    return {"origin": np.full(n, -1), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
            "hue": np.linspace(0, 360, n, endpoint=False)}


class Race:
    """A set of genomes driving one simulation. Used for training, replays and comparisons."""

    def __init__(self, track: Track, genomes: np.ndarray, layout: NetworkLayout, cfg: Config,
                 rng: np.random.Generator | None = None):
        self.sim = RaceSimulation(track, len(genomes), cfg, rng)
        self.drivers = Drivers(layout, genomes)
        self.actions = np.zeros((len(genomes), 3))
        # what each car last saw and chose while it was still racing (for the inspector)
        self.last_obs = np.zeros((len(genomes), self.sim.n_inputs))
        self.last_actions = np.zeros((len(genomes), 3))

    def step(self) -> bool:
        """Advance one physics tick. Returns True when the race is over."""
        if self.sim.done:
            return True
        active = self.sim.active
        obs = self.sim.observe()
        self.actions = self.drivers.act(obs)
        self.last_obs[active] = obs[active]
        self.last_actions[active] = self.actions[active]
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
    # contribution of each fitness term: for the generation's best car, and averaged over all cars
    fitness_best: dict = field(default_factory=dict)
    fitness_avg: dict = field(default_factory=dict)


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
        self.genomes = _f32(self.layout.random_genomes(self.cfg.evolution.population, self.rng))
        self.history: list[GenerationStats] = []
        self.generation_genomes: list[np.ndarray] = []   # every genome of every generation (float32)
        self.generation_fitness: list[np.ndarray] = []
        self.generation_lineage: list[dict[str, np.ndarray]] = []
        n = len(self.genomes)
        # family hue: generation-1 drivers get evenly spaced colours; children inherit their parent's
        self._hue_rng = np.random.default_rng(None if self.seed is None else self.seed + 1)
        self.lineage = {"origin": np.full(n, RANDOM), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                        "hue": self._hue_rng.permutation(np.linspace(0, 360, n, endpoint=False))}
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
        parts = fitness_components(sim, cfg.fitness)
        fitness = sum(parts.values())
        self.last_fitness = fitness
        stats = self._stats(sim, fitness)
        b = int(np.argmax(fitness))
        stats.fitness_best = {k: float(v[b]) for k, v in parts.items()}
        stats.fitness_avg = {k: float(v.mean()) for k, v in parts.items()}
        self.history.append(stats)

        best = int(np.argmax(fitness))
        self.best_genomes.append(self.genomes[best].copy())
        self.generation_genomes.append(self.genomes.astype(np.float32))
        self.generation_fitness.append(fitness.astype(np.float32))
        self.generation_lineage.append({k: v.copy() for k, v in self.lineage.items()})
        if fitness[best] > self.best_fitness_ever:
            self.best_fitness_ever = float(fitness[best])
            self.best_genome_ever = self.genomes[best].copy()
            self.best_generation_ever = self.generation

        genomes, lineage = next_generation_with_lineage(self.genomes, fitness, cfg.evolution, self.rng)
        hue = self.lineage["hue"][lineage["parent_a"]]
        children = lineage["origin"] != 1   # elites keep their colour exactly; children drift slightly
        hue = np.where(children, hue + self._hue_rng.normal(0, 4, len(hue)), hue) % 360
        self.lineage = {**lineage, "hue": hue}
        self.genomes = _f32(genomes)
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

    def genomes_of(self, generation: int) -> np.ndarray:
        """All genomes of a (1-based) completed generation, in car order."""
        return self.generation_genomes[generation - 1].astype(np.float64)

    def lineage_of(self, generation: int) -> dict[str, np.ndarray]:
        if generation - 1 < len(self.generation_lineage):
            return self.generation_lineage[generation - 1]
        return _unknown_lineage(len(self.generation_genomes[generation - 1]))

    def fitness_of(self, generation: int) -> np.ndarray:
        return self.generation_fitness[generation - 1].astype(np.float64)

    def track_of(self, generation: int) -> Track:
        name = self.history[generation - 1].track
        return load_track(name, self.cfg.race.track_seed if name == "random" else 0)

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
            gen_genomes=np.concatenate(self.generation_genomes) if self.generation_genomes
            else np.zeros((0, self.layout.n_params), np.float32),
            gen_fitness=np.concatenate(self.generation_fitness) if self.generation_fitness else np.zeros(0, np.float32),
            gen_sizes=np.array([len(g) for g in self.generation_genomes], dtype=int),
            **{f"lin_{k}": np.concatenate([l[k] for l in self.generation_lineage]) if self.generation_lineage
               else np.zeros(0) for k in ("origin", "parent_a", "parent_b", "hue")},
            **{f"cur_{k}": v for k, v in self.lineage.items()},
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
        if "gen_sizes" in d:
            cuts = np.cumsum(d["gen_sizes"])[:-1]
            t.generation_genomes = np.split(d["gen_genomes"], cuts) if len(d["gen_sizes"]) else []
            t.generation_fitness = np.split(d["gen_fitness"], cuts) if len(d["gen_sizes"]) else []
        if "lin_hue" in d and len(d["lin_hue"]) and "gen_sizes" in d:
            parts = {k: np.split(d[f"lin_{k}"], cuts) for k in ("origin", "parent_a", "parent_b", "hue")}
            t.generation_lineage = [{k: parts[k][i] for k in parts} for i in range(len(d["gen_sizes"]))]
            t.lineage = {k: d[f"cur_{k}"] for k in ("origin", "parent_a", "parent_b", "hue")}
        else:   # saved before lineage was recorded: origin unknown (-1) until new generations are bred
            t.generation_lineage = [_unknown_lineage(len(g)) for g in t.generation_genomes]
            t.lineage = _unknown_lineage(len(t.genomes))
        t._start_race()
        return t
