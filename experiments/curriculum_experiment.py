"""Does the training curriculum change how well drivers generalise?

Trains the same algorithm for the same number of generations with three track regimes:
    fixed   always the racetrack (drivers can memorise it)
    random  new random tracks every generation
    poet    POET-style curriculum of tracks that get harder as drivers improve
then races each run's best driver on held-out tracks it never trained on.

    python -m experiments.curriculum_experiment --gens 150 --seeds 2
    python -m experiments.curriculum_experiment --algorithm neat --gens 100
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import Config  # noqa: E402
from evolution.evolution import Trainer  # noqa: E402
from simulation.environment import FINISHED  # noqa: E402
from simulation.tracks import describe_spec, make_spec  # noqa: E402

MODES = ["fixed", "random", "poet"]
HELD_OUT = ["oval", "large", "hairpins", "technical"] + \
           [make_spec("random", 70_000 + k, d) for k, d in enumerate((0.2, 0.3, 0.4, 0.5, 0.6, 0.7))]


def train(mode: str, args, seed: int) -> Trainer:
    cfg = Config()
    cfg.evolution.algorithm = args.algorithm
    cfg.evolution.population = args.population
    cfg.race.track = "racetrack"
    cfg.race.track_mode = mode
    cfg.race.tracks_per_gen = args.tracks_per_gen
    cfg.race.random_difficulty = args.difficulty
    t = Trainer(cfg, seed=seed)
    start = time.perf_counter()
    for g in range(args.gens):
        s = t.run_generation()
        if not args.quiet and (g + 1) % max(1, args.gens // 10) == 0:
            print(f"  [{mode} seed {seed}] gen {s.generation:4d}  best {s.best_fitness:7.0f}  "
                  f"finish {s.completion_rate:4.0%}  ({time.perf_counter() - start:5.0f}s)")
    return t


def test(t: Trainer, specs: list[str]) -> list[dict]:
    policy = t.best_policy_ever
    rows = []
    for spec in specs:
        r = t.evaluate(policy, spec)
        rows.append({"track": describe_spec(spec), "finished": int(r.status[0] == FINISHED),
                     "progress": float(r.progress[0]),
                     "lap": float(r.best_laps[0]) if np.isfinite(r.best_laps[0]) else float("nan")})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gens", type=int, default=150)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--population", type=int, default=100)
    p.add_argument("--algorithm", default="ga", choices=["ga", "map_elites", "neat"])
    p.add_argument("--tracks-per-gen", type=int, default=1)
    p.add_argument("--difficulty", type=float, default=0.4)
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--out", default="experiments/results/curriculum")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in args.modes:
        for seed in range(args.seeds):
            t = train(mode, args, seed)
            for r in test(t, HELD_OUT):
                rows.append({"mode": mode, "seed": seed, **r})
            for r in test(t, ["racetrack"]):
                rows.append({"mode": mode, "seed": seed, **r, "track": "racetrack (fixed run trained here)"})

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    held = [r for r in rows if not r["track"].startswith("racetrack")]
    summary = {m: {"finish": np.mean([r["finished"] for r in held if r["mode"] == m]),
                   "progress": np.mean([r["progress"] for r in held if r["mode"] == m])} for m in args.modes}
    print("\nHeld-out tracks (never trained on):")
    for m, s in summary.items():
        print(f"  {m:7s} finished {s['finish']:5.0%}   average progress {s['progress']:5.0%}")

    tracks = list(dict.fromkeys(r["track"] for r in held))
    fig, ax = plt.subplots(figsize=(max(8, len(tracks) * 0.9), 4.2))
    width = 0.8 / len(args.modes)
    for k, m in enumerate(args.modes):
        vals = [np.mean([r["progress"] for r in held if r["mode"] == m and r["track"] == tr]) for tr in tracks]
        ax.bar(np.arange(len(tracks)) + k * width, vals, width, label=f"{m} (finished {summary[m]['finish']:.0%})")
    ax.set_xticks(np.arange(len(tracks)) + width * (len(args.modes) - 1) / 2)
    ax.set_xticklabels(tracks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("progress on held-out track")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Generalisation by training curriculum · {args.algorithm} · {args.gens} generations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "heldout.png", dpi=130)
    print(f"wrote {out / 'results.csv'} and {out / 'heldout.png'}")
    return summary


if __name__ == "__main__":
    main()
