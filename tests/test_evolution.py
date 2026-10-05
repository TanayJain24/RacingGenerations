import dataclasses

import numpy as np
import pytest

from config import Config, EvolutionConfig
from evolution.crossover import layer_crossover, uniform_crossover
from evolution.evolution import Trainer
from evolution.mutation import gaussian_mutation
from evolution.population import next_generation
from evolution.selection import rank, tournament
from ai.neural_network import NetworkLayout


def _pop(n=30, p=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, p)), rng.normal(size=n), rng


def test_next_generation_keeps_elites_and_size():
    genomes, fitness, rng = _pop()
    cfg = EvolutionConfig(population=30, elite=4)
    nxt = next_generation(genomes, fitness, cfg, rng)
    assert nxt.shape == genomes.shape
    order = np.argsort(-fitness)
    np.testing.assert_array_equal(nxt[:4], genomes[order[:4]])


def test_next_generation_can_resize_population():
    genomes, fitness, rng = _pop()
    nxt = next_generation(genomes, fitness, EvolutionConfig(population=50, elite=3), rng)
    assert nxt.shape == (50, genomes.shape[1])


def test_mutation_rate_zero_is_identity():
    genomes, _, rng = _pop()
    np.testing.assert_array_equal(gaussian_mutation(genomes, 0.0, 1.0, rng), genomes)


def test_mutation_rate_one_changes_everything():
    genomes, _, rng = _pop()
    assert np.all(gaussian_mutation(genomes, 1.0, 0.5, rng) != genomes)


def test_uniform_crossover_genes_from_a_parent():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(10, 50)), rng.normal(size=(10, 50))
    child = uniform_crossover(a, b, rng)
    assert np.all((child == a) | (child == b))
    assert (child == a).any() and (child == b).any()


def test_layer_crossover_genes_from_a_parent():
    rng = np.random.default_rng(2)
    layout = NetworkLayout(5, (4,), 3)
    a, b = layout.random_genomes(6, rng), layout.random_genomes(6, rng)
    child = layer_crossover(a, b, layout, rng)
    assert np.all((child == a) | (child == b))


def test_selection():
    fitness = np.array([0.1, 3.0, -1.0, 2.0])
    np.testing.assert_array_equal(rank(fitness), [1, 3, 0, 2])
    rng = np.random.default_rng(0)
    winners = tournament(np.arange(4), fitness, 200, 4, rng)
    assert np.mean(winners == 1) > 0.5


@pytest.fixture(scope="module")
def trained():
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.evolution.population = 40
    cfg.race.max_time = 30.0
    t = Trainer(cfg, seed=0)
    t.run(10)
    return t


def test_trainer_improves(trained):
    best = [h.best_fitness for h in trained.history]
    assert len(best) == 10
    assert best[-1] > best[0]
    # elites are re-evaluated deterministically, so best fitness never drops
    assert all(b2 >= b1 - 1e-9 for b1, b2 in zip(best, best[1:]))
    assert len(trained.best_genomes) == 10
    assert trained.best_of(1).shape == (trained.layout.n_params,)


def test_replay_reproduces_best_fitness(trained):
    from evolution.population import compute_fitness
    g = trained.best_of(10)
    race = trained.replay_race(g)
    race.run()
    f = compute_fitness(race.sim, trained.cfg.fitness)[0]
    assert f == pytest.approx(trained.history[-1].best_fitness, rel=1e-9)


def test_save_load_roundtrip(trained, tmp_path):
    path = trained.save(tmp_path / "model.npz")
    t2 = Trainer.load(path)
    np.testing.assert_array_equal(t2.genomes, trained.genomes)
    assert len(t2.best_genomes) == len(trained.best_genomes)
    np.testing.assert_array_equal(t2.best_genomes[-1], trained.best_genomes[-1])
    np.testing.assert_array_equal(t2.best_genome_ever, trained.best_genome_ever)
    assert t2.generation == trained.generation
    assert t2.best_fitness_ever == trained.best_fitness_ever
    assert len(t2.history) == len(trained.history)
    for a, b in zip(t2.history, trained.history):
        for k, v in dataclasses.asdict(b).items():
            w = getattr(a, k)
            if isinstance(v, float) and np.isnan(v):
                assert np.isnan(w), k
            else:
                assert w == v, k
    assert t2.cfg.to_dict() == trained.cfg.to_dict()
    t2.run_generation()   # still trainable


def test_lineage_records_origin_parents_and_family(tmp_path):
    from evolution.population import CROSSOVER, ELITE, MUTANT
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.evolution.population = 30
    cfg.evolution.elite = 3
    cfg.race.max_time = 10.0
    t = Trainer(cfg, seed=5)
    for _ in range(3):
        t.run_generation()
    lin, prev_fit = t.lineage, t.fitness_of(3)
    assert len(lin["origin"]) == 30
    # elites are the previous generation's top cars, in rank order, and keep their colour
    np.testing.assert_array_equal(lin["parent_a"][:3], np.argsort(-prev_fit, kind="stable")[:3])
    assert (lin["origin"][:3] == ELITE).all()
    np.testing.assert_allclose(lin["hue"][:3], t.lineage_of(3)["hue"][lin["parent_a"][:3]])
    children = lin["origin"][3:]
    assert np.isin(children, [MUTANT, CROSSOVER]).all()
    assert ((lin["parent_b"][3:] >= 0) == (children == CROSSOVER)).all()
    # lineage survives save/load
    t2 = Trainer.load(t.save(tmp_path / "run.npz"))
    np.testing.assert_array_equal(t2.lineage["parent_a"], lin["parent_a"])
    np.testing.assert_allclose(t2.lineage_of(2)["hue"], t.lineage_of(2)["hue"])


def test_random_mode_uses_a_new_track_every_generation_and_replays_exactly():
    from evolution.population import compute_fitness
    cfg = Config()
    assert cfg.race.track_mode == "random"          # the default
    cfg.evolution.population = 20
    cfg.race.max_time = 15.0
    t = Trainer(cfg, seed=3)
    for _ in range(4):
        t.run_generation()
    specs = [t.specs_of(g)[0] for g in range(1, 5)]
    assert len(set(specs)) == 4 and all(s.startswith("random:") for s in specs)
    race = t.replay_race(t.policy_of(2), t.track_of(2))
    race.run()
    np.testing.assert_allclose(compute_fitness(race.sim, cfg.fitness), t.fitness_of(2), atol=1e-3)
