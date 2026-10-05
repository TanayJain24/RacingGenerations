"""Generalisation: train on one track, then race the best drivers on every track.

For each seed, trains on `--track` for `--gens` generations, then replays the best genome
of selected generations (and the best of the final, never-raced population) on every
track. Writes a long-form table (`table.csv`), a mean-over-seeds pivot (`summary.csv`) and
heatmaps of completion and progress (`heatmap.png`).

    python -m experiments.generalization --track racetrack --gens 40 --seeds 3
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from evolution.evolution import Trainer
from evolution.population import compute_fitness
from experiments.runner import INK, INK_MUTED, base_config, base_parser, results_dir, write_csv
from simulation.environment import STATUS_NAMES
from simulation.tracks import TRACK_NAMES, load_track


def default_checkpoints(gens: int) -> list[int]:
    return sorted({max(1, round(gens * f)) for f in (0.1, 0.25, 0.5, 1.0)})


def final_population_best(trainer: Trainer) -> np.ndarray:
    """Race the final (unevaluated) population on the training track; return its best genome."""
    race = trainer.replay_race(trainer.genomes)
    race.run()
    return trainer.genomes[int(np.argmax(compute_fitness(race.sim, trainer.cfg.fitness)))]


def evaluate(trainer: Trainer, genome: np.ndarray, track_name: str) -> dict:
    race = trainer.replay_race(genome, track=load_track(track_name))
    race.run()
    sim = race.sim
    race_len = trainer.cfg.race.laps * sim.track.length
    lap = sim.best_lap_times()[0]
    return {
        "eval_track": track_name,
        "finished": int(sim.status[0] == 4),
        "progress": float(np.clip(sim.progress[0] / race_len, 0, 1)),
        "best_lap": float(lap),
        "status": STATUS_NAMES[int(sim.status[0])],
        "fitness": float(compute_fitness(sim, trainer.cfg.fitness)[0]),
    }


def heatmap(rows: list[dict], genomes: list[str], tracks: list[str], train_track: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(1.3 * len(tracks) * 2 + 3, 0.55 * len(genomes) + 2.2))
    for ax, (metric, title) in zip(axes, [("finished", "Completion rate"), ("progress", "Progress (fraction of race)")]):
        m = np.full((len(genomes), len(tracks)), np.nan)
        for i, g in enumerate(genomes):
            for j, t in enumerate(tracks):
                vals = [r[metric] for r in rows if r["genome"] == g and r["eval_track"] == t]
                if vals:
                    m[i, j] = np.mean(vals)
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(tracks)), [t + ("\n(train)" if t == train_track else "") for t in tracks],
                      fontsize=8, color=INK_MUTED)
        ax.set_yticks(range(len(genomes)), genomes, fontsize=8, color=INK_MUTED)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        for i in range(len(genomes)):
            for j in range(len(tracks)):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if m[i, j] > 0.6 else INK)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(f"Trained on {train_track}: performance on every track (mean over seeds)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0], gens=40)
    p.add_argument("--checkpoints", type=int, nargs="+", default=None,
                   help="generations whose best genome is evaluated (default: 10/25/50/100%% of --gens)")
    p.add_argument("--eval-tracks", nargs="+", default=TRACK_NAMES, choices=TRACK_NAMES)
    args = p.parse_args(argv)
    cfg = base_config(args)
    checkpoints = [g for g in (args.checkpoints or default_checkpoints(args.gens)) if 1 <= g <= args.gens]
    out_dir = results_dir(args.out or "generalization")

    rows = []
    for seed in range(args.seeds):
        trainer = Trainer(cfg, seed=seed)
        trainer.run(args.gens)
        candidates = [(f"gen {g} best", trainer.best_of(g)) for g in checkpoints]
        candidates.append(("final population best", final_population_best(trainer)))
        for label, genome in candidates:
            for t in args.eval_tracks:
                rows.append({"seed": seed, "train_track": args.track, "genome": label, **evaluate(trainer, genome, t)})
        if not args.quiet:
            final = [r for r in rows if r["seed"] == seed and r["genome"] == "final population best"]
            print(f"[generalization] seed {seed}: final best finished on "
                  f"{[r['eval_track'] for r in final if r['finished']]}", flush=True)

    labels = list(dict.fromkeys(r["genome"] for r in rows))
    summary = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g in labels:
            for t in args.eval_tracks:
                sub = [r for r in rows if r["genome"] == g and r["eval_track"] == t]
                summary.append({"genome": g, "eval_track": t, "train_track": args.track,
                                "completion": np.mean([r["finished"] for r in sub]),
                                "progress": np.mean([r["progress"] for r in sub]),
                                "best_lap": np.nanmin([r["best_lap"] for r in sub])})
    write_csv(rows, out_dir / "table.csv")
    write_csv(summary, out_dir / "summary.csv")
    heatmap(rows, labels, args.eval_tracks, args.track, out_dir / "heatmap.png")
    print(f"[generalization] wrote {out_dir}/table.csv, summary.csv, heatmap.png")
    return rows


if __name__ == "__main__":
    main()
