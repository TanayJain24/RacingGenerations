import json
from types import SimpleNamespace

import numpy as np
import pytest

from config import Config
from evolution.curriculum import make_curriculum
from evolution.evolution import Trainer
from evolution.poet import PoetCurriculum
from simulation.environment import CRASHED, FINISHED
from simulation.tracks import load_track_spec, parse_spec


def _cfg(**poet):
    cfg = Config()
    cfg.race.track_mode = "poet"
    for k, v in poet.items():
        setattr(cfg.poet, k, v)
    return cfg


def _result(spec, completion, best_progress=1.0, n=20):
    status = np.full(n, CRASHED)
    status[: int(round(completion * n))] = FINISHED
    progress = np.linspace(0, best_progress, n)[::-1].copy()
    return SimpleNamespace(spec=spec, status=status, progress=progress)


class FakePolicy:
    def __init__(self, n):
        self.n = n

    def subset(self, idx):
        return FakePolicy(len(np.atleast_1d(idx)))


class FakeTrainer:
    """Just enough of Trainer for PoetCurriculum: evaluate() returns scripted progress."""

    def __init__(self, progress_for, n=30):
        self.generation = 0
        self.policy = FakePolicy(n)
        self.last_fitness = np.arange(n, dtype=float)
        self.progress_for = progress_for      # fn(difficulty) -> best progress
        self.evaluated = []

    def evaluate(self, policy, spec, max_time=None):
        self.evaluated.append((policy.n, spec))
        best = self.progress_for(parse_spec(spec)[2])
        return SimpleNamespace(spec=spec, progress=np.array([best, best / 2]),
                               status=np.array([CRASHED, CRASHED]))


def _step(cur, trainer, completion=0.5):
    """Run one fake generation with every active track at `completion`."""
    trainer.generation += 1
    cur.after_generation(trainer, [_result(s, completion) for s in cur.tracks_for_generation(trainer.generation)])


def test_make_curriculum_and_starts_with_one_easy_track():
    cfg = _cfg()
    cur = make_curriculum(cfg, seed=3)
    assert isinstance(cur, PoetCurriculum)
    specs = cur.tracks_for_generation(1)
    assert len(specs) == 1
    assert parse_spec(specs[0])[0] == "random"
    assert parse_spec(specs[0])[2] == pytest.approx(cfg.poet.start_difficulty)
    load_track_spec(specs[0])     # a real, loadable track
    assert cur.extra_stats() == {"poet_active": 1, "poet_frontier": pytest.approx(0.1), "poet_retired": 0}
    ui = cur.ui_state()
    assert ui["kind"] == "poet" and len(ui["active"]) == 1 and ui["next_check"] == cfg.poet.check_every
    json.dumps(ui)


def test_no_new_track_until_solved_and_only_on_check_generations():
    cur = PoetCurriculum(_cfg(check_every=2), seed=0)
    tr = FakeTrainer(lambda d: 0.5)
    for _ in range(4):
        _step(cur, tr, completion=0.1)        # below solved_completion
    assert len(cur.active) == 1 and not tr.evaluated
    _step(cur, tr, completion=0.9)            # gen 5: solved, but not a check generation
    assert len(cur.active) == 1 and not tr.evaluated
    _step(cur, tr, completion=0.9)            # gen 6: check
    assert len(cur.active) == 2
    assert len(tr.evaluated) == cur.cfg.poet.candidates
    assert all(n == cur.cfg.poet.eval_top for n, _ in tr.evaluated)
    specs = cur.tracks_for_generation(7)
    # fresh-track mode: one brand-new layout per active difficulty level
    assert [parse_spec(x)[2] for x in specs] == [round(t["difficulty"], 2) for t in cur.active]
    assert not set(specs) & {t["spec"] for t in cur.active}
    cur.cfg.poet.fresh_tracks = False
    assert cur.tracks_for_generation(7) == [t["spec"] for t in cur.active]
    cur.cfg.poet.fresh_tracks = True


def test_new_track_is_harder_than_parent_and_most_novel():
    cfg = _cfg(check_every=1)
    cur = PoetCurriculum(cfg, seed=0)
    tr = FakeTrainer(lambda d: 0.5)
    _step(cur, tr, completion=1.0)
    parent, child = cur.active
    lo, hi = cfg.poet.difficulty_step
    assert parent["difficulty"] + lo - 0.006 <= child["difficulty"] <= parent["difficulty"] + hi + 0.006
    # every candidate passed, so the most novel (furthest difficulty) one is chosen
    diffs = [c["difficulty"] for c in cur.last_candidates]
    assert child["difficulty"] == pytest.approx(max(diffs))
    assert child["parent"] == parent["spec"] and child["created"] == 1


@pytest.mark.parametrize("best,verdict", [(0.99, "too easy"), (0.05, "too hard")])
def test_minimal_criterion_rejects_trivial_and_impossible(best, verdict):
    cur = PoetCurriculum(_cfg(check_every=1), seed=0)
    tr = FakeTrainer(lambda d: best)
    _step(cur, tr, completion=1.0)
    assert len(cur.active) == 1
    assert cur.failed_attempts == 1
    assert {c["verdict"] for c in cur.last_candidates} == {verdict}
    assert "no new track" in cur.ui_state()["last_event"]


def test_minimal_criterion_picks_only_eligible_candidate():
    # progress falls with difficulty; only a narrow difficulty band is learnable
    cur = PoetCurriculum(_cfg(check_every=1, mc_low=0.3, mc_high=0.6), seed=0)
    tr = FakeTrainer(lambda d: 1.0 - 4 * (d - 0.1))    # d=0.15 -> 0.8, d=0.25 -> 0.4
    _step(cur, tr, completion=1.0)
    ok = [c for c in cur.last_candidates if c["verdict"] == "ok"]
    if ok:
        assert len(cur.active) == 2
        assert 0.3 <= 1.0 - 4 * (cur.active[1]["difficulty"] - 0.1) <= 0.6 + 1e-9
    else:
        assert len(cur.active) == 1


def test_step_scale_adapts_when_all_too_easy():
    cur = PoetCurriculum(_cfg(check_every=1), seed=0)
    tr = FakeTrainer(lambda d: 1.0)
    _step(cur, tr, completion=1.0)
    assert cur.step_scale > 1.0


def test_respects_max_active_and_retires_oldest_solved():
    cur = PoetCurriculum(_cfg(check_every=1, max_active=3), seed=0)
    tr = FakeTrainer(lambda d: 0.5)
    first = cur.active[0]["spec"]
    for _ in range(6):
        _step(cur, tr, completion=1.0)
        assert len(cur.active) <= 3
    assert len(cur.active) == 3
    assert len(cur.retired) == 6 + 1 - 3
    assert cur.retired[0]["spec"] == first
    assert cur.retired[0]["retired_at"] == 3
    created = [t["created"] for t in cur.active]
    assert created == sorted(created)
    ui = cur.ui_state()
    assert ui["frontier"] == pytest.approx(max(t["difficulty"] for t in cur.active + cur.retired))
    assert all("retired_at" in t for t in ui["retired"])
    assert len(ui["events"]) <= 20
    json.dumps(ui)


def test_only_solved_tracks_retired_first():
    cur = PoetCurriculum(_cfg(check_every=1, max_active=2), seed=0)
    tr = FakeTrainer(lambda d: 0.5)
    _step(cur, tr, completion=1.0)           # adds track B (active: A solved, B)
    a, b = cur.active
    # next gen: A not reported (stays solved), B unsolved -> A is the one retired
    tr.generation += 1
    cur.after_generation(tr, [_result(b["spec"], 0.0)])
    assert [t["spec"] for t in cur.retired] == [a["spec"]]
    assert b in cur.active


def test_state_round_trip_and_deterministic():
    def run(seed):
        cur = PoetCurriculum(_cfg(check_every=1, max_active=2), seed=seed)
        tr = FakeTrainer(lambda d: 0.5)
        for _ in range(3):
            _step(cur, tr, completion=1.0)
        return cur, tr

    cur, tr = run(7)
    state = json.loads(json.dumps(cur.state()))
    clone = PoetCurriculum(_cfg(check_every=1, max_active=2), seed=7)
    clone.load(state)
    assert clone.state() == cur.state()
    assert clone.ui_state() == cur.ui_state()
    assert clone.extra_stats() == cur.extra_stats()
    # both continue identically
    tr2 = FakeTrainer(lambda d: 0.5)
    tr2.generation = tr.generation
    _step(cur, tr, completion=1.0)
    _step(clone, tr2, completion=1.0)
    assert clone.state() == cur.state()
    assert run(7)[0].state() == run(7)[0].state()
    assert run(7)[0].state()["active"] != run(8)[0].state()["active"]


def test_end_to_end_trainer_poet(tmp_path):
    # 20 s races are too short to finish a lap, so "solved" is forced (completion >= 0) to make the
    # curriculum actually branch: real candidate tracks get raced by real drivers
    cfg = _cfg(check_every=2, solved_completion=0.0, mc_low=0.01, mc_high=1.0, candidates=3, eval_top=5,
               max_active=3)
    cfg.evolution.population = 30
    cfg.race.max_time = 20
    t = Trainer(cfg, seed=1)
    assert isinstance(t.curriculum, PoetCurriculum)
    stats = t.run(10)
    assert len(stats) == 10
    for s in stats:
        assert {"poet_active", "poet_frontier", "poet_retired"} <= set(s.extra)
        assert 1 <= len(s.tracks) <= 3
    assert stats[-1].extra["poet_frontier"] > cfg.poet.start_difficulty
    assert stats[-1].extra["poet_active"] == 3 and stats[-1].extra["poet_retired"] >= 1
    assert len(stats[-1].tracks) == 3
    ui = t.curriculum.ui_state()
    json.dumps(ui)
    assert t.gen_specs == t.curriculum.tracks_for_generation(t.generation)

    path = t.save(tmp_path / "poet.npz")
    t2 = Trainer.load(path)
    assert isinstance(t2.curriculum, PoetCurriculum)
    assert t2.curriculum.state() == t.curriculum.state()
    assert t2.gen_specs == t.gen_specs
    t2.run(2)
