"""POET-style co-evolving track curriculum.

Inspired by Wang et al. 2019, "Paired Open-Ended Trailblazer (POET)", simplified to a single
shared driver population: instead of one agent per environment, every generation the whole
population races on all *active* tracks (fitness averaged), and the set of active tracks evolves.

Loop (every `PoetConfig.check_every` generations, in `after_generation`):

  1. Each active track keeps its latest completion rate / best progress (updated every generation
     from the trainer's race results). A track is *solved* once completion >= `solved_completion`.
  2. If some active track is solved, mutate the hardest solved one into `candidates` new tracks:
     a fresh procedural seed and difficulty = parent + U(difficulty_step), capped at 1.
  3. Race the current top `eval_top` drivers on each candidate. *Minimal criterion*: a candidate
     is eligible only if the best of them reaches between `mc_low` and `mc_high` of the lap
     (neither impossible nor trivial).
  4. Of the eligible candidates, add the most *novel* one (difficulty furthest from every active
     and retired track; ties -> the lowest best-progress, i.e. hardest-but-learnable).
  5. If that leaves more than `max_active` tracks, the oldest solved track is retired into the
     archive with its stats.

Everything is deterministic given the run seed (track seeds come from a counter, random draws
from `np.random.default_rng([seed, attempt])`), and `state()` / `load()` capture all of it so
a saved run resumes exactly.

If every candidate of an attempt is too easy the difficulty step is scaled up for the next
attempt (x1.5, at most x4); if every candidate is too hard it is scaled back down (min x0.5).
This keeps the frontier moving when a population generalises better than the step size assumes.
"""
from __future__ import annotations

import numpy as np

from config import Config
from evolution.curriculum import Curriculum
from simulation.environment import FINISHED
from simulation.tracks import describe_spec, make_spec, parse_spec

MAX_EVENTS = 20
SEED_BASE = 2_000_000          # keeps POET track seeds away from the "random" mode seeds
FRESH_BASE = 3_000_000         # seeds of the per-generation layouts in fresh-track mode
STEP_SCALE_RANGE = (0.5, 4.0)


def _f(x) -> float | None:
    """JSON-safe float (None for NaN / missing)."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


class PoetCurriculum(Curriculum):
    mode = "poet"

    def __init__(self, cfg: Config, seed: int | None = None):
        super().__init__(cfg, seed)
        self.active: list[dict] = []
        self.retired: list[dict] = []
        self.events: list[str] = []
        self.attempts = 0             # curriculum checks that tried to make new tracks
        self.track_counter = 0        # tracks ever created (drives seeds)
        self.failed_attempts = 0
        self.step_scale = 1.0
        self.last_generation = 0
        self.last_candidates: list[dict] = []
        self._add_track(self.cfg.poet.start_difficulty, created=0)
        self._log(f"Start: {describe_spec(self.active[0]['spec'])}")

    # ------------------------------------------------------------- helpers

    @property
    def pcfg(self):
        return self.cfg.poet

    def _next_seed(self) -> int:
        s = SEED_BASE + (self.seed % 1000) * 10_000 + self.track_counter
        self.track_counter += 1
        return s

    def _new_spec(self, difficulty: float) -> str:
        return make_spec("random", self._next_seed(), float(np.clip(difficulty, 0.0, 1.0)))

    def _add_track(self, difficulty: float, created: int, spec: str | None = None,
                   best_progress: float | None = None, parent: str | None = None) -> dict:
        spec = spec or self._new_spec(difficulty)
        entry = {"spec": spec, "name": describe_spec(spec), "difficulty": float(parse_spec(spec)[2]),
                 "created": int(created), "parent": parent, "completion": 0.0,
                 "best_progress": _f(best_progress) or 0.0, "solved": False, "solved_at": None,
                 "generations": 0}
        self.active.append(entry)
        return entry

    def _log(self, msg: str) -> None:
        self.events.append(msg)
        del self.events[:-MAX_EVENTS]

    def _all_difficulties(self) -> list[float]:
        return [t["difficulty"] for t in self.active + self.retired]

    @property
    def frontier(self) -> float:
        return float(max(self._all_difficulties()))

    def next_check(self) -> int:
        k = max(1, int(self.pcfg.check_every))
        return (self.last_generation // k + 1) * k

    # ----------------------------------------------------------- interface

    def tracks_for_generation(self, generation: int) -> list[str]:
        if not self.pcfg.fresh_tracks:
            return [t["spec"] for t in self.active]
        # Each active entry is a difficulty *level*: race a brand-new layout at that difficulty
        # every generation, so drivers climb the curriculum without memorising specific tracks.
        self._gen_specs = [make_spec("random", FRESH_BASE + (self.seed % 1000) * 1_000_000 + generation * 10 + i,
                                     t["difficulty"]) for i, t in enumerate(self.active)]
        return list(self._gen_specs)

    def after_generation(self, trainer, results: list) -> None:
        generation = int(getattr(trainer, "generation", self.last_generation + 1))
        self.last_generation = generation
        by_spec = {r.spec: r for r in results}
        fresh = getattr(self, "_gen_specs", None) if self.pcfg.fresh_tracks else None
        for i, t in enumerate(self.active):
            r = by_spec.get(fresh[i]) if fresh and i < len(fresh) else by_spec.get(t["spec"])
            if r is None:
                continue
            t["completion"] = float(np.mean(r.status == FINISHED))
            t["best_progress"] = float(np.max(r.progress))
            t["generations"] += 1
            if not t["solved"] and t["completion"] >= self.pcfg.solved_completion:
                t["solved"], t["solved_at"] = True, generation

        if generation % max(1, int(self.pcfg.check_every)) == 0:
            self._check(trainer, generation)

    def _check(self, trainer, generation: int) -> None:
        p = self.pcfg
        solved = [t for t in self.active if t["solved"]]
        if not solved:          # nothing to branch from (and, when full, nothing to retire)
            return
        fitness = getattr(trainer, "last_fitness", None)
        if fitness is None:
            return

        parent = max(solved, key=lambda t: (t["difficulty"], -t["created"]))
        rng = np.random.default_rng([abs(int(self.seed)), self.attempts])
        self.attempts += 1
        lo, hi = p.difficulty_step
        k = max(1, int(p.eval_top))
        top = np.argsort(-np.asarray(fitness), kind="stable")[:k]
        drivers = trainer.policy.subset(top)

        cands = []
        for _ in range(max(1, int(p.candidates))):
            step = rng.uniform(lo, hi) * self.step_scale
            diff = float(min(1.0, parent["difficulty"] + step))
            spec = self._new_spec(diff)
            res = trainer.evaluate(drivers, spec)
            best = float(np.max(res.progress))
            verdict = "too hard" if best < p.mc_low else "too easy" if best > p.mc_high else "ok"
            cands.append({"spec": spec, "difficulty": float(parse_spec(spec)[2]),
                          "best_progress": best, "verdict": verdict})
        self.last_candidates = cands

        ok = [c for c in cands if c["verdict"] == "ok"]
        if not ok:
            self.failed_attempts += 1
            n_easy = sum(c["verdict"] == "too easy" for c in cands)
            if n_easy == len(cands):
                self.step_scale = min(STEP_SCALE_RANGE[1], self.step_scale * 1.5)
            elif n_easy == 0:
                self.step_scale = max(STEP_SCALE_RANGE[0], self.step_scale / 1.5)
            self._log(f"Gen {generation}: no new track from {parent['name']} — {n_easy} too easy, "
                      f"{len(cands) - n_easy} too hard (step x{self.step_scale:.2f})")
            return

        existing = self._all_difficulties()
        best_c = max(ok, key=lambda c: (round(min(abs(c["difficulty"] - d) for d in existing), 6),
                                        -c["best_progress"]))
        new = self._add_track(best_c["difficulty"], generation, spec=best_c["spec"],
                              best_progress=best_c["best_progress"], parent=parent["spec"])
        msg = (f"Gen {generation}: added {new['name']} — best driver reached "
               f"{best_c['best_progress']:.0%} ({len(ok)}/{len(cands)} candidates passed)")
        if len(self.active) > p.max_active:
            old = [t for t in self.active[:-1] if t["solved"]] or self.active[:-1]
            victim = old[0]   # active is ordered by creation, so this is the oldest
            self.active.remove(victim)
            self.retired.append({**victim, "retired_at": generation})
            msg += f"; retired {victim['name']}"
        self._log(msg)

    # --------------------------------------------------------------- views

    def extra_stats(self) -> dict:
        return {"poet_active": len(self.active), "poet_frontier": self.frontier,
                "poet_retired": len(self.retired)}

    @staticmethod
    def _public(t: dict, retired: bool = False) -> dict:
        d = {"spec": t["spec"], "name": t["name"], "difficulty": float(t["difficulty"]),
             "created": int(t["created"]), "completion": float(t["completion"]),
             "best_progress": float(t["best_progress"]), "solved": bool(t["solved"])}
        if retired:
            d["retired_at"] = int(t["retired_at"])
        return d

    def ui_state(self) -> dict:
        return {
            "kind": "poet",
            "active": [self._public(t) for t in self.active],
            "retired": [self._public(t, True) for t in self.retired],
            "frontier": self.frontier,
            "next_check": self.next_check(),
            "last_event": self.events[-1] if self.events else "",
            "events": list(self.events),
            "candidates": [dict(c) for c in self.last_candidates],
        }

    # ------------------------------------------------------- save / load

    def state(self) -> dict:
        return {
            "version": 1,
            "seed": int(self.seed),
            "active": [dict(t) for t in self.active],
            "retired": [dict(t) for t in self.retired],
            "events": list(self.events),
            "attempts": self.attempts,
            "track_counter": self.track_counter,
            "failed_attempts": self.failed_attempts,
            "step_scale": self.step_scale,
            "last_generation": self.last_generation,
            "last_candidates": [dict(c) for c in self.last_candidates],
        }

    def load(self, state: dict) -> None:
        if not state or not state.get("active"):
            return
        self.active = [dict(t) for t in state["active"]]
        self.retired = [dict(t) for t in state.get("retired", [])]
        self.events = list(state.get("events", []))
        self.attempts = int(state.get("attempts", 0))
        self.track_counter = int(state.get("track_counter", len(self.active) + len(self.retired)))
        self.failed_attempts = int(state.get("failed_attempts", 0))
        self.step_scale = float(state.get("step_scale", 1.0))
        self.last_generation = int(state.get("last_generation", 0))
        self.last_candidates = [dict(c) for c in state.get("last_candidates", [])]
