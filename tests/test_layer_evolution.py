import numpy as np

from ai.layered_network import LayeredGenome, LayeredPolicy
from config import Config
from evolution.evolution import Trainer
from evolution.layer_evolution import LayerEvolution
from evolution.population import compute_fitness


def _genome(hidden=(6, 5), seed=0):
    return LayeredGenome.random(15, hidden, 3, np.random.default_rng(seed))


def _x(n=8, seed=1):
    return np.random.default_rng(seed).uniform(-1, 1, (n, 15))


def test_add_neuron_preserves_function_exactly():
    g, x = _genome(), _x()
    before = g.forward(x)[-1]
    g.add_neuron(0, np.random.default_rng(2))
    assert g.hidden == (7, 5)
    np.testing.assert_allclose(g.forward(x)[-1], before, atol=1e-12)


def test_remove_neuron_and_layer_change_shape():
    g = _genome((6, 5, 4))
    g.remove_neuron(1, 2)
    assert g.hidden == (6, 4, 4)
    g.remove_layer(1)
    assert g.hidden == (6, 4) and g.sizes == [15, 6, 4, 3]
    g.remove_layer(0)
    g.remove_layer(0)
    assert g.hidden == () and g.sizes == [15, 3]


def test_add_layer_is_close_to_function_preserving():
    g, x = _genome((6,)), _x()
    before = g.forward(x)[-1]
    g.add_layer(1, np.random.default_rng(3), noise=0.0)
    assert g.hidden == (6, 6)
    assert np.abs(g.forward(x)[-1] - before).max() < 0.35   # tanh(h) ~ h, not exact


def test_batched_policy_matches_per_genome_forward_with_mixed_shapes():
    gs = [_genome((6, 5), 0), _genome((3,), 1), _genome((6, 5), 2), _genome((), 3)]
    pol = LayeredPolicy(gs)
    x = _x(4)
    ref = np.array([g.forward(x[i])[-1] for i, g in enumerate(gs)])
    np.testing.assert_allclose(pol.outputs(x), ref, atol=1e-12)
    np.testing.assert_allclose(pol.subset([1, 3]).outputs(x[[1, 3]]), ref[[1, 3]], atol=1e-12)
    graph = pol.graph(1)
    assert len(graph["nodes"]) == 15 + 3 + 3 and len(graph["edges"]) == 15 * 3 + 3 * 3
    assert len(pol.node_values(1, x[1])) == len(graph["nodes"])


def test_snapshot_pack_unpack_is_exact():
    cfg = Config()
    alg = LayerEvolution(cfg, 15, np.random.default_rng(0))
    alg.population[3].add_layer(0, np.random.default_rng(1))
    alg.population[5].remove_layer(0)
    snaps = [alg.snapshot(), alg.snapshot()]
    back = LayerEvolution.unpack_snapshots(LayerEvolution.pack_snapshots(snaps))
    x = _x(len(alg.population))
    np.testing.assert_array_equal(alg.policy_from_snapshot(back[1]).act(x), alg.policy().act(x))


def test_trainer_evolves_shapes_learns_saves_and_replays(tmp_path):
    cfg = Config()
    cfg.race.track_mode = "fixed"
    cfg.evolution.algorithm = "layers"
    cfg.evolution.population = 40
    cfg.race.max_time = 20.0
    cfg.layers.add_layer_rate = cfg.layers.remove_layer_rate = 0.2
    t = Trainer(cfg, seed=0)
    stats = t.run(8)
    assert stats[-1].best_fitness > stats[0].best_fitness
    assert stats[-1].extra["architectures"] > 1                    # shapes really diverge
    assert sum(s.extra["mutations"].get("add layer", 0) for s in stats) > 0
    assert sum(s.extra["mutations"].get("remove neuron", 0) for s in stats) > 0
    race = t.replay_race(t.policy_of(6), t.track_of(6))
    race.run()
    np.testing.assert_allclose(compute_fitness(race.sim, cfg.fitness), t.fitness_of(6), atol=1e-3)
    t2 = Trainer.load(t.save(tmp_path / "run.npz"))
    a, b = t.run_generation(), t2.run_generation()
    assert a.best_fitness == b.best_fitness                          # continues identically
