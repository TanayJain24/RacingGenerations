import io
import json

import numpy as np
import pytest

from ai.neat_network import NEATPolicy
from config import Config
from evolution.evolution import Trainer
from evolution.neat import NEAT, Genome
from evolution.population import CROSSOVER, ELITE, MUTANT, RANDOM

N_IN = 6


def _neat(pop=30, seed=0, **neat):
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.evolution.population = pop
    for k, v in neat.items():
        setattr(cfg.neat, k, v)
    return NEAT(cfg, N_IN, np.random.default_rng(seed), seed)


def _grow(alg, rounds=15, seed=1):
    """Lots of structural mutation plus a few generations of random selection."""
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        for g in alg.population:
            alg.add_node(g)
            alg.add_connection(g)
            alg.add_connection(g)
            if g.n_conn and rng.random() < 0.3:
                g.en[rng.integers(g.n_conn)] ^= True
        alg._policy = None
        alg.tell(rng.normal(size=len(alg.population)), {})
    return alg


def _check_valid(alg, g):
    ni, outs = alg.n_inputs, set(alg.outputs.tolist())
    assert g.is_acyclic()
    assert np.all(np.diff(g.inn) > 0)                         # sorted, unique innovations
    pairs = list(zip(g.src.tolist(), g.dst.tolist()))
    assert len(set(pairs)) == len(pairs)                      # no duplicate connections
    hidden = set(g.hidden.tolist())
    assert len(hidden) == len(g.hidden)
    for a, b in pairs:
        assert a <= ni or a in hidden                         # inputs / bias / hidden only
        assert b in outs or b in hidden                       # never into an input or the bias
        assert alg.innovations[(a, b)] == g.inn[pairs.index((a, b))]


def _reference_outputs(alg, g, obs):
    """Slow per-genome evaluation straight from the genes (recursive, memoised)."""
    ni = alg.n_inputs
    incoming = {}
    for a, b, w, e in zip(g.src, g.dst, g.w, g.en):
        if e:
            incoming.setdefault(int(b), []).append((int(a), float(w)))
    memo = {}

    def value(n):
        if n < ni:
            return obs[n]
        if n == ni:
            return 1.0
        if n not in memo:
            memo[n] = np.tanh(sum(w * value(a) for a, w in incoming.get(n, [])))
        return memo[n]

    return np.array([value(int(o)) for o in alg.outputs])


# ----------------------------------------------------------------- structure

def test_initial_population():
    alg = _neat(pop=40)
    assert len(alg.population) == 40
    for g in alg.population:
        assert g.n_conn >= 1 and len(g.hidden) == 0
        _check_valid(alg, g)
        assert np.all(g.w == g.w.astype(np.float32))
    lin = alg.lineage()
    assert np.all(lin["origin"] == RANDOM) and np.all(lin["parent_a"] == -1)


def test_structural_mutations_keep_network_acyclic_and_valid():
    alg = _grow(_neat(pop=20), rounds=20)
    assert np.mean([len(g.hidden) for g in alg.population]) > 1
    for g in alg.population:
        _check_valid(alg, g)
    pol = alg.policy()   # compiles (raises on a cycle)
    assert pol.n == 20


def test_add_connection_never_creates_cycle():
    alg = _neat(pop=1)
    g = Genome([], [], [], [], [], [])
    o = int(alg.outputs[0])
    h1, h2 = 100, 101
    g.hidden = np.array([h1, h2])
    g.add(alg._innovation(0, h1), 0, h1, 1.0)
    g.add(alg._innovation(h1, h2), h1, h2, 1.0)
    g.add(alg._innovation(h2, o), h2, o, 1.0)
    for _ in range(200):
        alg.add_connection(g)
    assert g.is_acyclic()
    assert (h2, h1) not in set(zip(g.src.tolist(), g.dst.tolist()))


def test_add_node_splits_connection_and_preserves_function():
    alg = _neat(pop=1)
    o = int(alg.outputs[0])
    g = Genome([], [alg._innovation(0, o)], [0], [o], [0.7], [True])
    obs = np.zeros(N_IN)
    obs[0] = 1e-3
    before = _reference_outputs(alg, g, obs)
    assert alg.add_node(g)
    new = int(g.hidden[0])
    assert not g.en[g.inn == alg.innovations[(0, o)]][0]                 # old connection disabled
    assert g.w[g.inn == alg.innovations[(0, new)]][0] == 1.0             # in -> new: weight 1
    assert g.w[g.inn == alg.innovations[(new, o)]][0] == pytest.approx(0.7)  # new -> out: old weight
    after = _reference_outputs(alg, g, obs)
    np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-12)
    # the same split in another genome reuses the node id and innovation numbers
    g2 = Genome([], [alg._innovation(0, o)], [0], [o], [-0.3], [True])
    alg.add_node(g2)
    assert int(g2.hidden[0]) == new
    np.testing.assert_array_equal(np.sort(g2.inn), np.sort(g.inn))


def test_crossover_aligns_genes_by_innovation():
    alg = _neat(pop=1, seed=3)
    # innovations 0..5; a has 0,1,2,4 (+ excess 5), b has 0,1,3
    a = Genome([], [0, 1, 2, 4, 5], [0, 1, 2, 3, 4], [7, 7, 7, 7, 7], [1., 2., 3., 4., 5.], [True] * 5)
    b = Genome([], [0, 1, 3], [0, 1, 5], [7, 7, 7], [-1., -2., -3.], [True, False, True])
    seen_b = set()
    for _ in range(50):
        child = alg.crossover(a, b, fa=10.0, fb=1.0)
        np.testing.assert_array_equal(child.inn, a.inn)      # structure of the fitter parent
        assert child.w[0] in (1., -1.) and child.w[1] in (2., -2.)
        np.testing.assert_array_equal(child.w[2:], a.w[2:])  # disjoint + excess from the fitter
        seen_b |= {i for i in (0, 1) if child.w[i] < 0}
    assert seen_b == {0, 1}                                   # matching genes come from both parents
    child = alg.crossover(a, b, fa=1.0, fb=10.0)             # b fitter -> b's structure
    np.testing.assert_array_equal(child.inn, b.inn)


def test_distance_counts_excess_disjoint_and_weights():
    alg = _neat(pop=1, c_excess=1.0, c_disjoint=2.0, c_weight=0.5)
    a = Genome([], [0, 1, 2, 4, 5], [0] * 5, [9] * 5, [1., 1., 1., 1., 1.], [True] * 5)
    b = Genome([], [0, 1, 3], [0] * 3, [9] * 3, [2., 0., 0.], [True] * 3)
    # matching 0,1 (|dw| = 1, 1); disjoint 2, 3; excess 4, 5; N = 5
    assert alg.distance(a, b) == pytest.approx(1 * 2 / 5 + 2 * 2 / 5 + 0.5 * 1.0)
    assert alg.distance(a, a.copy()) == 0.0


def test_speciation_groups_identical_genomes():
    alg = _neat(pop=30)
    base = alg.population[0]
    alg.species = {}
    clones = [base.copy() for _ in range(30)]
    species_of = alg._speciate(clones, [None] * 30)
    assert len(set(species_of.tolist())) == 1
    # a genome sharing no genes is at distance (E + D) / N = 2 -> its own species below that
    alg.species = {}
    alg.threshold = 1.5
    other = alg._random_genome()
    far = Genome([], other.inn + 1000, other.src, other.dst, other.w, other.en)
    species_of = alg._speciate([base.copy(), base.copy(), far], [None] * 3)
    assert species_of[0] == species_of[1] != species_of[2]


# --------------------------------------------------------------- population

def test_population_size_lineage_and_species_invariants():
    alg = _neat(pop=40, seed=4)
    rng = np.random.default_rng(0)
    prev_n = 40
    for gen in range(25):
        if gen == 15:
            alg.cfg.evolution.population = 33     # the UI may resize the population
        f = rng.normal(size=prev_n) * 50 - 100      # negative fitness must work
        alg.tell(f, {})
        n = alg.cfg.evolution.population
        assert len(alg.population) == n
        lin = alg.lineage()
        assert all(len(v) == n for v in lin.values())
        assert set(lin["origin"].tolist()) <= {ELITE, MUTANT, CROSSOVER}
        assert np.all((lin["parent_a"] >= 0) & (lin["parent_a"] < prev_n))
        assert np.all(lin["parent_b"] < prev_n)
        assert np.all((lin["origin"] == CROSSOVER) == (lin["parent_b"] >= 0))
        # the best driver is always carried over unchanged
        best = int(np.argmax(f))
        assert best in lin["parent_a"][lin["origin"] == ELITE]
        # hue = species colour
        for i, sid in enumerate(alg.species_of):
            assert lin["hue"][i] == alg.species[sid].hue
        assert sum(len(s.members) for s in alg.species.values()) == n
        for g in alg.population:
            _check_valid(alg, g)
        prev_n = n
    stats = alg.extra_stats()
    assert set(stats) == {"species", "avg_hidden_nodes", "avg_connections", "compat_threshold"}
    ui = json.loads(json.dumps(alg.ui_state()))
    assert ui["kind"] == "neat" and sum(s["size"] for s in ui["species"]) == 33


def test_stagnant_species_are_removed_but_not_the_best():
    alg = _neat(pop=40, seed=5, stagnation=3)
    for _ in range(12):
        alg.tell(np.zeros(len(alg.population)), {})   # nobody ever improves
    # every species that survived is either young or holds the best driver
    for s in alg.species.values():
        assert alg.generation - s.created <= 4 or alg.generation - s.last_improved <= 4 or len(alg.species) == 1
    assert len(alg.population) == 40


# ----------------------------------------------------------------- policy

def test_batched_act_matches_reference_evaluation():
    alg = _grow(_neat(pop=25, seed=2), rounds=12)
    pol = alg.policy()
    obs = np.random.default_rng(7).uniform(-1, 1, (25, N_IN))
    out = pol.outputs(obs)
    ref = np.array([_reference_outputs(alg, g, o) for g, o in zip(alg.population, obs)])
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)
    act = pol.act(obs)
    assert act.shape == (25, 3)
    assert np.all((act[:, 1] >= 0) & (act[:, 1] <= 1) & (act[:, 2] >= 0))
    # a subset gives bit-identical rows
    idx = [3, 0, 17]
    np.testing.assert_array_equal(pol.subset(idx).act(obs[idx]), act[idx])


def test_graph_and_node_values():
    alg = _grow(_neat(pop=10, seed=6), rounds=10)
    pol = alg.policy()
    labels = [f"s{k}" for k in range(N_IN)]
    obs = np.random.default_rng(1).uniform(-1, 1, N_IN)
    for i, g in enumerate(alg.population):
        gr = pol.graph(i, labels)
        nodes, edges = gr["nodes"], gr["edges"]
        assert gr["kind"] == "neat"
        cols = [n["col"] for n in nodes]
        assert cols == sorted(cols)
        assert [n["label"] for n in nodes[:N_IN + 1]] == labels + ["bias"]
        assert all(n["col"] == 0 for n in nodes[:N_IN + 1])
        assert [n["label"] for n in nodes[-3:]] == ["steer", "throttle", "brake"]
        assert all(n["col"] == cols[-1] for n in nodes[-3:])
        assert sum(n["kind"] == "hidden" for n in nodes) == len(g.hidden)
        assert len(edges) == int(g.en.sum())
        assert all(nodes[a]["col"] < nodes[b]["col"] for a, b, _ in edges)
        vals = pol.node_values(i, obs)
        assert len(vals) == len(nodes)
        assert vals[N_IN] == 1.0
        np.testing.assert_allclose(vals[-3:], pol.outputs(np.tile(obs, (pol.n, 1)))[i], atol=1e-3)


def test_snapshots_pack_unpack_reproduce_actions_exactly():
    alg = _neat(pop=20, seed=8)
    rng = np.random.default_rng(3)
    snaps, actions = [], []
    obs = rng.uniform(-1, 1, (20, N_IN))
    for _ in range(10):
        snaps.append(alg.snapshot())
        actions.append(alg.policy().act(obs))
        alg.tell(rng.normal(size=20), {})
    packed = alg.pack_snapshots(snaps)
    assert all(isinstance(v, np.ndarray) and v.dtype != object for v in packed.values())
    buf = io.BytesIO()
    np.savez_compressed(buf, **packed)
    buf.seek(0)
    loaded = dict(np.load(buf, allow_pickle=False))
    restored = NEAT.unpack_snapshots(loaded)
    assert len(restored) == 10
    for snap, act in zip(restored, actions):
        pol = alg.policy_from_snapshot(snap)
        np.testing.assert_array_equal(pol.act(obs), act)
        np.testing.assert_array_equal(pol.subset([5]).act(obs[[5]]), act[[5]])
    assert NEAT.unpack_snapshots(NEAT.pack_snapshots([])) == []


def test_state_round_trip_continues_identically():
    a = _grow(_neat(pop=20, seed=9), rounds=5)
    arrays, meta = a.state_arrays()
    meta = json.loads(json.dumps(meta))
    b = _neat(pop=20, seed=123)
    b.load_state(arrays, meta)
    obs = np.random.default_rng(0).uniform(-1, 1, (20, N_IN))
    np.testing.assert_array_equal(a.policy().act(obs), b.policy().act(obs))
    for k in ("origin", "parent_a", "parent_b", "hue"):
        np.testing.assert_array_equal(a.lineage()[k], b.lineage()[k])
    assert a.extra_stats() == b.extra_stats()
    # same RNG state -> same next generation
    a.rng, b.rng = np.random.default_rng(42), np.random.default_rng(42)
    f = np.linspace(-5, 5, 20)
    a.tell(f, {})
    b.tell(f, {})
    np.testing.assert_array_equal(a.policy().act(obs), b.policy().act(obs))
    assert a.next_inn == b.next_inn and a.next_node == b.next_node


# ---------------------------------------------------------------- trainer

def test_trainer_runs_neat_learns_and_saves(tmp_path):
    cfg = Config()
    cfg.race.track_mode = "fixed"   # deterministic track: best fitness can't drop
    cfg.evolution.algorithm = "neat"
    cfg.evolution.population = 40
    cfg.race.max_time = 20
    t = Trainer(cfg, seed=1)
    hist = t.run(8)
    assert [h.algorithm for h in hist] == ["neat"] * 8
    best = [h.best_fitness for h in hist]
    assert max(best[-3:]) > best[0]
    assert all(b2 >= b1 - 1e-9 for b1, b2 in zip(best, best[1:]))   # champion is always kept
    assert {"species", "avg_hidden_nodes", "avg_connections", "compat_threshold"} <= set(hist[-1].extra)

    # replaying a recorded generation reproduces its fitness exactly
    g = len(hist)
    race = t.replay_race(t.policy_of(g), t.track_of(g))
    race.run()
    from evolution.population import compute_fitness
    np.testing.assert_allclose(compute_fitness(race.sim, cfg.fitness), t.fitness_of(g), rtol=1e-6)

    path = t.save(tmp_path / "neat_run.npz")
    t2 = Trainer.load(path)
    assert t2.algorithm.name == "neat" and t2.generation == t.generation
    obs = np.random.default_rng(0).uniform(-1, 1, (40, t.n_inputs))
    np.testing.assert_array_equal(t2.algorithm.policy().act(obs), t.algorithm.policy().act(obs))
    for gen in (1, 5, 8):
        np.testing.assert_array_equal(t2.policy_of(gen).act(obs), t.policy_of(gen).act(obs))
        np.testing.assert_array_equal(t2.lineage_of(gen)["hue"], t.lineage_of(gen)["hue"])
    more = t2.run(2)
    assert len(t2.history) == 10 and more[-1].population == 40
    assert more[-1].best_fitness >= best[-1] - 1e-9
