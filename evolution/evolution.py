"""The evolution loop.

`Race` couples a RaceSimulation with a batch of drivers (a Policy). `Trainer` owns an
Algorithm (GA, MAP-Elites or NEAT) and a Curriculum (which tracks to race on). Each
generation races the algorithm's drivers on one or more tracks, averages their fitness,
and tells the algorithm, which breeds the next generation.

The trainer can be advanced step-by-step (so the UI can render the live race and stay
responsive) or a whole generation at a time (headless).
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ai.policy import MLPPolicy
from config import Config
from evolution.algorithms import algorithm_class, f32, make_algorithm, unknown_lineage
from evolution.curriculum import make_curriculum
from evolution.population import fitness_components
from simulation.environment import CRASHED, FINISHED, STUCK, WRONG_WAY, RaceSimulation, n_inputs_for
from simulation.tracks import Track, describe_spec, load_track_spec, make_spec


class Race:
    """A batch of drivers racing one simulation. Used for training, replays and comparisons."""

    def __init__(self, track: Track, policy, cfg: Config, rng: np.random.Generator | None = None):
        self.policy = policy
        self.sim = RaceSimulation(track, policy.n, cfg, rng)
        self.actions = np.zeros((policy.n, 3))
        # what each car last saw and chose while it was still racing (for the inspector)
        self.last_obs = np.zeros((policy.n, self.sim.n_inputs))
        self.last_actions = np.zeros((policy.n, 3))

    def step(self) -> bool:
        """Advance one physics tick. Returns True when the race is over."""
        if self.sim.done:
            return True
        active = self.sim.active
        obs = self.sim.observe()
        self.actions = self.policy.act(obs)
        self.last_obs[active] = obs[active]
        self.last_actions[active] = self.actions[active]
        self.sim.step(self.actions)
        return self.sim.done

    def run(self) -> None:
        while not self.step():
            pass


@dataclass
class RaceResult:
    """Outcome of one race (one track) for every driver."""
    spec: str
    parts: dict                 # fitness components, each (n,)
    status: np.ndarray
    progress: np.ndarray        # fraction of the race distance, clipped to [0, 1]
    finish_times: np.ndarray    # nan if not finished
    best_laps: np.ndarray
    behaviour: np.ndarray       # (n, 2) avg speed, avg |offset| / half-width
    sim_time: float

    @property
    def fitness(self) -> np.ndarray:
        return sum(self.parts.values())

    @classmethod
    def from_sim(cls, sim: RaceSimulation, cfg: Config) -> "RaceResult":
        race_len = cfg.race.laps * sim.track.length
        return cls(spec=sim.track.spec or sim.track.name, parts=fitness_components(sim, cfg.fitness),
                   status=sim.status.copy(), progress=np.clip(sim.progress / race_len, 0, 1),
                   finish_times=sim.finish_times(), best_laps=sim.best_lap_times(),
                   behaviour=sim.behaviour(), sim_time=float(sim.time))


@dataclass
class GenerationStats:
    generation: int
    track: str
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    best_lap: float            # nan if nobody finished (averaged over tracks when racing several)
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
    algorithm: str = "ga"
    tracks: list = field(default_factory=list)       # spec of every track raced this generation
    per_track: list = field(default_factory=list)    # [{spec, name, completion, best_lap, best_progress}]
    extra: dict = field(default_factory=dict)        # algorithm / curriculum specific numbers


class Trainer:
    def __init__(self, cfg: Config | None = None, seed: int | None = None):
        self.cfg = cfg or Config()
        self.seed = seed if seed is not None else self.cfg.evolution.seed
        self.rng = np.random.default_rng(self.seed)
        self.n_inputs = n_inputs_for(self.cfg)
        self.reset()

    # ---------------------------------------------------------------- control

    def reset(self) -> None:
        """Throw away all progress and start from a fresh population."""
        self.algorithm = make_algorithm(self.cfg, self.n_inputs, self.rng, self.seed)
        self.curriculum = make_curriculum(self.cfg, self.seed)
        self.generation = 1
        self.history: list[GenerationStats] = []
        self.generation_snapshots: list = []          # every driver of every generation
        self.generation_fitness: list[np.ndarray] = []
        self.generation_lineage: list[dict[str, np.ndarray]] = []
        self.generation_behaviour: list[np.ndarray] = []
        self.best_index: list[int] = []               # index of each generation's best driver
        self.best_fitness_ever = -np.inf
        self.best_generation_ever = 0
        self.last_fitness: np.ndarray | None = None
        self._start_generation()

    def set_track(self, name: str, seed: int = 0) -> None:
        """Train on one fixed track from now on; the current generation restarts on it."""
        self.cfg.race.track = name
        self.cfg.race.track_seed = seed
        self.set_track_mode("fixed")

    def set_track_mode(self, mode: str) -> None:
        """Switch between fixed / random / poet tracks; the current generation restarts."""
        self.cfg.race.track_mode = mode
        self.curriculum = make_curriculum(self.cfg, self.seed)
        self._start_generation()

    # --- convenience views used by the UI, experiments and tests
    @property
    def layout(self):
        return getattr(self.algorithm, "layout", None)

    @property
    def genomes(self) -> np.ndarray:
        return self.algorithm.genomes

    @genomes.setter
    def genomes(self, value: np.ndarray) -> None:
        self.algorithm.genomes = f32(np.asarray(value))
        self._start_generation()

    @property
    def lineage(self) -> dict[str, np.ndarray]:
        return self.algorithm.lineage()

    @property
    def track(self) -> Track:
        return self.race.sim.track

    @property
    def sim(self) -> RaceSimulation:
        return self.race.sim

    @property
    def race_count(self) -> tuple[int, int]:
        """(index of the race in progress, races this generation), 1-based."""
        return self.race_index + 1, len(self.gen_specs)

    def _start_generation(self) -> None:
        self.policy = self.algorithm.policy()
        self.gen_specs = self.curriculum.tracks_for_generation(self.generation)
        self.race_index = 0
        self._results: list[RaceResult] = []
        self._wall_start = time.perf_counter()
        self._start_race()

    def _start_race(self) -> None:
        track = load_track_spec(self.gen_specs[self.race_index])
        self.race = Race(track, self.policy, self.cfg, self.rng)

    def step(self, n: int = 1) -> GenerationStats | None:
        """Advance the live race by up to `n` ticks. Returns stats if a generation ended."""
        for _ in range(n):
            if self.race.step():
                stats = self._end_race()
                if stats is not None:
                    return stats
        return None

    def run_generation(self) -> GenerationStats:
        """Run the rest of the current generation headless."""
        while True:
            self.race.run()
            stats = self._end_race()
            if stats is not None:
                return stats

    def run(self, generations: int, callback=None) -> list[GenerationStats]:
        out = []
        for _ in range(generations):
            stats = self.run_generation()
            out.append(stats)
            if callback:
                callback(stats)
        return out

    def evaluate(self, policy, spec: str, max_time: float | None = None) -> RaceResult:
        """Race `policy` on a track headless without touching the training state (used by POET)."""
        cfg = copy.deepcopy(self.cfg)
        cfg.race.start_jitter = 0.0
        if max_time is not None:
            cfg.race.max_time = max_time
        race = Race(load_track_spec(spec), policy, cfg)
        race.run()
        return RaceResult.from_sim(race.sim, cfg)

    # -------------------------------------------------------------- evolution

    def _end_race(self) -> GenerationStats | None:
        self._results.append(RaceResult.from_sim(self.race.sim, self.cfg))
        self.race_index += 1
        if self.race_index < len(self.gen_specs):
            self._start_race()
            return None
        return self._end_generation()

    def _end_generation(self) -> GenerationStats:
        results, cfg = self._results, self.cfg
        parts = {k: np.mean([r.parts[k] for r in results], axis=0) for k in results[0].parts}
        fitness = sum(parts.values())
        behaviour = np.mean([r.behaviour for r in results], axis=0)
        self.last_fitness = fitness
        stats = self._stats(results, fitness)
        b = int(np.argmax(fitness))
        stats.fitness_best = {k: float(v[b]) for k, v in parts.items()}
        stats.fitness_avg = {k: float(v.mean()) for k, v in parts.items()}

        # record this generation exactly as it raced, so it can be replayed later
        self.generation_snapshots.append(self.algorithm.snapshot())
        self.generation_fitness.append(fitness.astype(np.float32))
        self.generation_lineage.append({k: np.asarray(v).copy() for k, v in self.algorithm.lineage().items()})
        self.generation_behaviour.append(behaviour.astype(np.float32))
        self.best_index.append(b)
        if fitness[b] > self.best_fitness_ever:
            self.best_fitness_ever = float(fitness[b])
            self.best_generation_ever = self.generation

        self.curriculum.after_generation(self, results)
        self.algorithm.tell(fitness, {"behaviour": behaviour, "parts": parts, "results": results})
        stats.extra = {**self.algorithm.extra_stats(), **self.curriculum.extra_stats()}
        self.history.append(stats)
        self.generation += 1
        self._start_generation()
        return stats

    def _stats(self, results: list[RaceResult], fitness: np.ndarray) -> GenerationStats:
        def nan_or(f, xs):
            xs = np.asarray(xs, dtype=float)
            return float(f(xs)) if np.isfinite(xs).any() else float("nan")

        per_track = []
        for r in results:
            fin = r.status == FINISHED
            lap = nan_or(np.nanmin, r.best_laps)
            per_track.append({"spec": r.spec, "name": describe_spec(r.spec), "completion": float(fin.mean()),
                              "best_lap": lap if np.isfinite(lap) else None,   # None, not NaN: JSON-safe
                              "best_progress": float(r.progress.max())})
        laps = np.concatenate([r.finish_times / max(self.cfg.race.laps, 1) for r in results])
        progress = np.mean([r.progress for r in results], axis=0)
        return GenerationStats(
            generation=self.generation,
            track=describe_spec(results[0].spec),
            best_fitness=float(fitness.max()),
            avg_fitness=float(fitness.mean()),
            median_fitness=float(np.median(fitness)),
            best_lap=nan_or(np.nanmean, [np.nan if p["best_lap"] is None else p["best_lap"] for p in per_track]),
            avg_lap=nan_or(np.nanmean, laps),
            completion_rate=float(np.mean([p["completion"] for p in per_track])),
            crash_rate=float(np.mean([(r.status == CRASHED).mean() for r in results])),
            stuck_rate=float(np.mean([np.isin(r.status, [STUCK, WRONG_WAY]).mean() for r in results])),
            best_progress=float(progress.max()),
            avg_progress=float(progress.mean()),
            population=len(fitness),
            mutation_rate=self.cfg.evolution.mutation_rate,
            mutation_strength=self.cfg.evolution.mutation_strength,
            sim_time=float(sum(r.sim_time for r in results)),
            wall_time=time.perf_counter() - self._wall_start,
            algorithm=self.algorithm.name,
            tracks=[r.spec for r in results],
            per_track=per_track,
        )

    # ------------------------------------------------------- replays / compare

    def replay_race(self, drivers, track: Track | None = None) -> Race:
        """A fresh race of a Policy (or MLP genome array), e.g. the best of selected generations."""
        cfg = copy.deepcopy(self.cfg)
        cfg.race.start_jitter = 0.0
        policy = drivers if hasattr(drivers, "act") else MLPPolicy(self.layout, np.atleast_2d(drivers))
        return Race(track or self.track, policy, cfg)

    def policy_of(self, generation: int, ids=None):
        """Drivers of a (1-based) completed generation, in car order (optionally a subset)."""
        policy = self.algorithm.policy_from_snapshot(self.generation_snapshots[generation - 1])
        return policy if ids is None else policy.subset(ids)

    def best_policy_of(self, generation: int):
        return self.policy_of(generation, [self.best_index[generation - 1]])

    @property
    def best_policy_ever(self):
        return self.best_policy_of(self.best_generation_ever) if self.best_index else None

    def fitness_of(self, generation: int) -> np.ndarray:
        return self.generation_fitness[generation - 1].astype(np.float64)

    def lineage_of(self, generation: int) -> dict[str, np.ndarray]:
        if generation - 1 < len(self.generation_lineage):
            return self.generation_lineage[generation - 1]
        return unknown_lineage(len(self.generation_fitness[generation - 1]))

    def behaviour_of(self, generation: int) -> np.ndarray:
        return self.generation_behaviour[generation - 1].astype(np.float64)

    def specs_of(self, generation: int) -> list[str]:
        h = self.history[generation - 1]
        return h.tracks or [make_spec(h.track, self.cfg.race.track_seed if h.track == "random" else 0)]

    def track_of(self, generation: int, index: int = 0) -> Track:
        specs = self.specs_of(generation)
        return load_track_spec(specs[min(index, len(specs) - 1)])

    # --- fixed-topology (genome array) helpers, for GA / MAP-Elites runs
    def genomes_of(self, generation: int) -> np.ndarray:
        return np.asarray(self.generation_snapshots[generation - 1], dtype=np.float64)

    def best_of(self, generation: int) -> np.ndarray:
        return self.genomes_of(generation)[self.best_index[generation - 1]]

    @property
    def best_genomes(self) -> list[np.ndarray]:
        return [self.best_of(g) for g in range(1, len(self.best_index) + 1)]

    @property
    def best_genome_ever(self) -> np.ndarray | None:
        return self.best_of(self.best_generation_ever) if self.best_index else None

    # ------------------------------------------------------------- save / load

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        alg_arrays, alg_meta = self.algorithm.state_arrays()
        snaps = self.algorithm.pack_snapshots(self.generation_snapshots)
        lin = self.generation_lineage
        np.savez_compressed(
            path,
            **{f"snap_{k}": v for k, v in snaps.items()},
            **{f"alg_{k}": v for k, v in alg_arrays.items()},
            gen_fitness=np.concatenate(self.generation_fitness) if self.generation_fitness else np.zeros(0, np.float32),
            gen_sizes=np.array([len(f) for f in self.generation_fitness], dtype=int),
            gen_behaviour=np.concatenate(self.generation_behaviour) if self.generation_behaviour
            else np.zeros((0, 2), np.float32),
            best_index=np.array(self.best_index, dtype=int),
            **{f"lin_{k}": np.concatenate([l[k] for l in lin]) if lin else np.zeros(0)
               for k in ("origin", "parent_a", "parent_b", "hue")},
            meta=json.dumps({
                "format": 2,
                "generation": self.generation,
                "seed": self.seed,
                "best_fitness_ever": self.best_fitness_ever,
                "best_generation_ever": self.best_generation_ever,
                "algorithm": self.algorithm.name,
                "algorithm_state": alg_meta,
                "curriculum_state": self.curriculum.state(),
                "config": self.cfg.to_dict(),
                "history": [asdict(h) for h in self.history],
            }),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trainer":
        d = dict(np.load(path, allow_pickle=False))
        meta = json.loads(str(d["meta"]))
        t = cls(Config.from_dict(meta["config"]), meta.get("seed"))
        t.generation = meta["generation"]
        t.best_fitness_ever = meta["best_fitness_ever"]
        t.best_generation_ever = meta["best_generation_ever"]
        t.history = [GenerationStats(**h) for h in meta["history"]]
        sizes = d.get("gen_sizes", np.zeros(0, int))
        cuts = np.cumsum(sizes)[:-1]
        split = (lambda a: np.split(a, cuts) if len(sizes) else [])

        if meta.get("format", 1) >= 2:
            alg_cls = algorithm_class(meta.get("algorithm", "ga"))
            t.generation_snapshots = alg_cls.unpack_snapshots(
                {k[5:]: v for k, v in d.items() if k.startswith("snap_")})
            t.algorithm.load_state({k[4:]: v for k, v in d.items() if k.startswith("alg_")},
                                   meta.get("algorithm_state", {}))
            t.best_index = d["best_index"].tolist()
            t.generation_behaviour = split(d["gen_behaviour"])
            t.curriculum.load(meta.get("curriculum_state", {}))
        else:   # format 1: GA run saved before algorithms/curricula existed
            t.generation_snapshots = split(d["gen_genomes"]) if "gen_genomes" in d else []
            state = {"genomes": d["genomes"]}
            if "cur_hue" in d:
                state.update({f"lin_{k}": d[f"cur_{k}"] for k in ("origin", "parent_a", "parent_b", "hue")})
            t.algorithm.load_state(state, {})
            t.best_index = [int(np.argmax(f)) for f in split(d["gen_fitness"])]
            t.generation_behaviour = [np.full((n, 2), np.nan, np.float32) for n in sizes]
        t.generation_fitness = split(d["gen_fitness"])
        if "lin_hue" in d and len(d["lin_hue"]):
            parts = {k: split(d[f"lin_{k}"]) for k in ("origin", "parent_a", "parent_b", "hue")}
            t.generation_lineage = [{k: parts[k][i] for k in parts} for i in range(len(sizes))]
        else:   # saved before lineage was recorded
            t.generation_lineage = [unknown_lineage(n) for n in sizes]
        t._start_generation()
        return t
