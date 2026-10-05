import json

import numpy as np
import pytest

from config import Config
from evolution.evolution import Trainer
from evolution.map_elites import MapElites
from evolution.population import CROSSOVER, MUTANT, RANDOM


def _alg(population=20, random_init=30, seed=0, n_inputs=6):
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.network.hidden = (4,)
    cfg.evolution.population = population
    cfg.map_elites.random_init = random_init
    return MapElites(cfg, n_inputs, np.random.default_rng(seed), seed)


def _tell(alg, fitness, behaviour):
    alg.tell(np.asarray(fitness, float), {"behaviour": np.asarray(behaviour, float)})


def test_cell_index_and_clipping():
    alg = _alg()
    nx, ny = alg.bins
    lo_s, hi_s = alg.speed_range
    lo_o, hi_o = alg.offset_range
    b = np.array([[lo_s - 5, lo_o - 1], [hi_s + 50, hi_o + 3], [hi_s + 1, lo_o - 1],
                  [lo_s, hi_o * 10], [np.nan, np.nan]])
    cells = alg.cell_of(b)
    assert cells.tolist() == [0, nx * ny - 1, (nx - 1) * ny, ny - 1, 0]
    # interior point: speed bin 3, offset bin 2
    s = lo_s + (hi_s - lo_s) * 3.5 / nx
    o = lo_o + (hi_o - lo_o) * 2.5 / ny
    assert alg.cell_of([[s, o]])[0] == 3 * ny + 2


def test_insertion_keeps_better_elite():
    alg = _alg(random_init=4)
    g0 = alg.genomes.copy()
    beh = [[5.0, 0.1], [5.0, 0.1], [20.0, 0.7], [100.0, 5.0]]   # 0,1 share a cell; 3 clips to the corner
    _tell(alg, [1.0, 3.0, 2.0, 7.0], beh)
    assert alg.coverage() == pytest.approx(3 / alg.n_cells)
    c01, c2, c3 = alg.cell_of(beh)[[0, 2, 3]]
    assert c3 == alg.n_cells - 1
    np.testing.assert_array_equal(alg.arc_genomes[c01], g0[1])
    assert alg.arc_fitness[c01] == 3.0
    id_before = alg.arc_ids[c01]

    # a worse driver in the same cell does not replace the elite, a better one does
    worse = alg.genomes[0].copy()
    alg.insert(worse[None], np.array([2.5]), np.array([[5.0, 0.1]]), np.array([0.0]))
    np.testing.assert_array_equal(alg.arc_genomes[c01], g0[1])
    better = np.full(alg.layout.n_params, 0.5)
    added = alg.insert(better[None], np.array([4.0]), np.array([[5.0, 0.1]]), np.array([10.0]))
    assert added.tolist() == [True]
    np.testing.assert_array_equal(alg.arc_genomes[c01], better)
    assert alg.arc_ids[c01] > id_before and alg.arc_hue[c01] == 10.0
    s = alg.extra_stats()
    assert s["archive_size"] == 3 and s["archive_best"] == 7.0
    assert s["qd_score"] == pytest.approx(sum(f - alg.min_fitness for f in (4.0, 2.0, 7.0)))


def test_batch_sizes_and_lineage():
    alg = _alg(population=20, random_init=30)
    assert alg.policy().n == 30
    lin = alg.lineage()
    assert (lin["origin"] == RANDOM).all() and len(lin["hue"]) == 30
    assert np.allclose(np.sort(lin["hue"]), np.linspace(0, 360, 30, endpoint=False))
    rng = np.random.default_rng(1)
    for _ in range(4):
        n = alg.policy().n
        _tell(alg, rng.normal(size=n), rng.uniform([0, 0], [30, 1], size=(n, 2)))
        assert alg.policy().n == 20 and alg.genomes.shape == (20, alg.layout.n_params)
        lin = alg.lineage()
        assert np.isin(lin["origin"], [MUTANT, CROSSOVER]).all()
        assert (lin["parent_a"] == -1).all() and (lin["parent_b"] == -1).all()
        assert np.isin(alg.parents[:, 0], alg.arc_ids[alg.occupied]).all()
        # children's hue stays close to their parent elite's hue
        d = np.abs((lin["hue"] - alg.arc_hue[alg.parent_cells[:, 0]] + 180) % 360 - 180)
        assert d.max() < 30
        np.testing.assert_array_equal(alg.genomes, alg.genomes.astype(np.float32).astype(np.float64))


def test_archive_policy_returns_stored_genomes():
    alg = _alg(random_init=10)
    rng = np.random.default_rng(2)
    _tell(alg, rng.normal(size=10), rng.uniform([0, 0], [24, 0.8], size=(10, 2)))
    cells = alg.occupied[:3].tolist()
    pol = alg.archive_policy(cells)
    np.testing.assert_array_equal(pol.genomes, alg.arc_genomes[cells])
    lin = alg.archive_lineage(cells)
    np.testing.assert_array_equal(lin["hue"], alg.arc_hue[cells])
    empty = next(c for c in range(alg.n_cells) if alg.arc_ids[c] < 0)
    with pytest.raises(IndexError):
        alg.archive_policy([empty])
    ui = alg.ui_state()
    json.dumps(ui)
    assert ui["kind"] == "map_elites" and len(ui["cells"]) == len(alg.occupied)
    assert ui["best_cell"] == int(alg.occupied[np.argmax(alg.arc_fitness[alg.occupied])])
    c = ui["cells"][0]
    assert c["cell"] == c["ix"] * alg.bins[1] + c["iy"] and c["finished"] is None


def test_state_round_trip():
    alg = _alg(random_init=25)
    rng = np.random.default_rng(3)
    for _ in range(3):
        n = alg.policy().n
        _tell(alg, rng.normal(size=n), rng.uniform([0, 0], [30, 1], size=(n, 2)))
    arrays, meta = alg.state_arrays()
    meta = json.loads(json.dumps(meta))
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    other = _alg(random_init=25, seed=99)
    other.load_state(arrays, meta)
    for k in ("genomes", "arc_genomes", "arc_fitness", "arc_hue", "arc_found", "arc_ids", "arc_finished",
              "parents", "_hue", "_origin"):
        np.testing.assert_array_equal(getattr(other, k), getattr(alg, k))
    np.testing.assert_array_equal(other.arc_behaviour, alg.arc_behaviour)
    # identical continuation
    f, b = rng.normal(size=20), rng.uniform([0, 0], [30, 1], size=(20, 2))
    _tell(alg, f, b)
    _tell(other, f, b)
    np.testing.assert_array_equal(other.genomes, alg.genomes)
    assert other.extra_stats() == alg.extra_stats()


def test_iso_line_variation():
    alg = _alg(random_init=10)
    alg.variation = "iso_line"
    rng = np.random.default_rng(4)
    _tell(alg, rng.normal(size=10), rng.uniform([0, 0], [24, 0.8], size=(10, 2)))
    assert alg.genomes.shape == (20, alg.layout.n_params) and np.isfinite(alg.genomes).all()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.evolution.algorithm = "map_elites"
    cfg.evolution.population = 40
    cfg.map_elites.random_init = 40
    cfg.race.max_time = 20.0
    t = Trainer(cfg, seed=0)
    t.run(8)
    return t, tmp_path_factory.mktemp("me")


def test_trainer_map_elites_grows_archive(trained):
    t, _ = trained
    cov = [h.extra["coverage"] for h in t.history]
    qd = [h.extra["qd_score"] for h in t.history]
    assert all(np.diff(cov) >= 0) and all(np.diff(qd) >= 0)     # an archive never shrinks
    assert cov[-1] > cov[0] and qd[-1] > qd[0]
    assert t.history[-1].extra["archive_best"] >= max(h.best_fitness for h in t.history) - 1e-9
    ui = t.algorithm.ui_state()
    json.dumps(ui)
    assert all(c["finished"] in (True, False) for c in ui["cells"])
    # replaying an elite reproduces its archived fitness
    best = ui["best_cell"]
    race = t.replay_race(t.algorithm.archive_policy([best]))
    race.run()
    from evolution.evolution import RaceResult
    assert RaceResult.from_sim(race.sim, t.cfg).fitness[0] == pytest.approx(t.algorithm.arc_fitness[best])


def test_trainer_map_elites_save_load_continue(trained):
    t, tmp = trained
    path = t.save(tmp / "run.npz")
    t2 = Trainer.load(path)
    assert t2.algorithm.name == "map_elites" and t2.generation == t.generation
    np.testing.assert_array_equal(t2.genomes, t.genomes)
    np.testing.assert_array_equal(t2.algorithm.arc_fitness, t.algorithm.arc_fitness)
    assert t2.algorithm.extra_stats() == t.algorithm.extra_stats()
    np.testing.assert_array_equal(t2.genomes_of(3), t.genomes_of(3))
    s1 = t.run(2)
    s2 = t2.run(2)
    assert [s.best_fitness for s in s1] == [s.best_fitness for s in s2]
    np.testing.assert_array_equal(t2.genomes, t.genomes)
    assert t2.algorithm.extra_stats() == t.algorithm.extra_stats()
