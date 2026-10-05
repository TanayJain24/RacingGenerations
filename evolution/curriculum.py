"""Which track(s) each generation races on.

    cur = make_curriculum(cfg, seed)
    specs = cur.tracks_for_generation(generation)     # list of track spec strings
    cur.after_generation(trainer, results)             # results: list[RaceResult], one per spec
    cur.extra_stats()                                  # merged into GenerationStats.extra
    cur.ui_state()                                     # JSON for the dashboard (or None)
    cur.state() / cur.load(state)                      # JSON-serialisable, for save files

Modes (RaceConfig.track_mode):
    fixed   always the configured track
    random  `tracks_per_gen` brand-new procedurally generated tracks every generation, so
            drivers cannot memorise a layout and have to learn to drive in general
    poet    a POET-style curriculum of generated tracks that gets harder as drivers improve
"""
from __future__ import annotations

from config import Config
from simulation.tracks import make_spec

CURRICULA = {
    "fixed": "One track, every generation",
    "random": "Brand-new random tracks every generation (learn to drive, not to memorise)",
    "poet": "POET-style curriculum: tracks evolve and get harder as the drivers improve",
}


class Curriculum:
    mode = "base"

    def __init__(self, cfg: Config, seed: int | None = None):
        self.cfg = cfg
        self.seed = seed or 0

    def tracks_for_generation(self, generation: int) -> list[str]:
        raise NotImplementedError

    def after_generation(self, trainer, results: list) -> None:
        pass

    def extra_stats(self) -> dict:
        return {}

    def ui_state(self) -> dict | None:
        return None

    def state(self) -> dict:
        return {}

    def load(self, state: dict) -> None:
        pass


class FixedTrack(Curriculum):
    mode = "fixed"

    def tracks_for_generation(self, generation):
        return [make_spec(self.cfg.race.track, self.cfg.race.track_seed)]


class RandomTracks(Curriculum):
    mode = "random"

    def tracks_for_generation(self, generation):
        race = self.cfg.race
        k = max(1, int(race.tracks_per_gen))
        # deterministic per (run seed, generation, index) so any generation can be replayed exactly
        return [make_spec("random", (self.seed % 1000) * 100_000 + generation * 10 + j, race.random_difficulty)
                for j in range(k)]


def make_curriculum(cfg: Config, seed: int | None = None) -> Curriculum:
    mode = cfg.race.track_mode
    if mode == "fixed":
        return FixedTrack(cfg, seed)
    if mode == "random":
        return RandomTracks(cfg, seed)
    if mode == "poet":
        from evolution.poet import PoetCurriculum
        return PoetCurriculum(cfg, seed)
    raise KeyError(f"unknown track mode {mode!r}; choose from {list(CURRICULA)}")
