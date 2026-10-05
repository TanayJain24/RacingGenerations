"""Shared headless experiment runner.

Runs a grid of named config variants x seeds for N generations, writes every
`GenerationStats` row to `experiments/results/<name>/runs.csv`, a final-generation
summary to `summary.csv`, and plots mean ± std across seeds into `curves.png`.

    from experiments.runner import Variant, run_grid, plot_curves
    rows = run_grid("mutation", [Variant("rate 0.05", cfg)], seeds=[0, 1], gens=20)
    plot_curves(rows, out_dir / "curves.png")
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from evolution.evolution import Trainer  # noqa: E402
from simulation.tracks import TRACK_NAMES  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

# Categorical series colours, fixed order (validated reference palette, light mode).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

DEFAULT_METRICS = [
    ("best_fitness", "Best fitness"),
    ("completion_rate", "Completion rate"),
    ("best_lap", "Best lap (s)"),
]


@dataclass
class Variant:
    label: str
    cfg: Config
    trainer_cls: type = Trainer
    extra: dict = field(default_factory=dict)   # extra columns written to the CSV


# ------------------------------------------------------------------------ CLI


def base_parser(description: str, gens: int = 30, seeds: int = 3) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--gens", type=int, default=gens, help=f"generations per run (default {gens})")
    p.add_argument("--seeds", type=int, default=seeds, help=f"number of seeds per variant (default {seeds})")
    p.add_argument("--track", default="racetrack", choices=TRACK_NAMES, help="training track (fixed mode)")
    p.add_argument("--track-mode", default="fixed", choices=["fixed", "random", "poet"],
                   help="fixed: always --track; random: a new generated track every generation")
    p.add_argument("--population", type=int, default=None, help="override population size")
    p.add_argument("--max-time", type=float, default=None, help="override simulated seconds per race")
    p.add_argument("--laps", type=int, default=None, help="override laps per race")
    p.add_argument("--out", default=None, help="results directory name (default: experiment name)")
    p.add_argument("--quiet", action="store_true")
    return p


def base_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    cfg.race.track = args.track
    cfg.race.track_mode = args.track_mode
    if args.population is not None:
        cfg.evolution.population = args.population
    if args.max_time is not None:
        cfg.race.max_time = args.max_time
    if args.laps is not None:
        cfg.race.laps = args.laps
    return cfg


def results_dir(name: str) -> Path:
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------- running


def run_grid(name: str, variants: list[Variant], seeds: list[int], gens: int,
             verbose: bool = True, out_dir: Path | None = None) -> list[dict]:
    """Train every variant with every seed; return (and write) one row per generation."""
    out_dir = out_dir or results_dir(name)
    rows: list[dict] = []
    t0 = time.perf_counter()
    for v in variants:
        for seed in seeds:
            trainer = v.trainer_cls(copy.deepcopy(v.cfg), seed=seed)
            best_so_far = -np.inf
            for _ in range(gens):
                s = trainer.run_generation()
                best_so_far = max(best_so_far, s.best_fitness)
                rows.append({"variant": v.label, "seed": seed, **v.extra, **asdict(s),
                             "best_so_far": best_so_far})
            if verbose:
                last = rows[-1]
                print(f"[{name}] {v.label:<18} seed {seed}: best {last['best_fitness']:8.1f}  "
                      f"completion {last['completion_rate']:.3f}  best lap {last['best_lap']:.2f}  "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
    write_csv(rows, out_dir / "runs.csv")
    write_csv(summarize(rows), out_dir / "summary.csv")
    return rows


def write_csv(rows: list[dict], path: Path) -> Path:
    if not rows:
        return path
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def _labels(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(r["variant"] for r in rows))


def curve(rows: list[dict], label: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(generations, mean, std) of `metric` across seeds for one variant (nan-aware)."""
    sub = [r for r in rows if r["variant"] == label]
    gens = np.array(sorted({r["generation"] for r in sub}))
    seeds = sorted({r["seed"] for r in sub})
    m = np.full((len(seeds), len(gens)), np.nan)
    gi = {g: i for i, g in enumerate(gens)}
    si = {s: i for i, s in enumerate(seeds)}
    for r in sub:
        m[si[r["seed"]], gi[r["generation"]]] = float(r[metric])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return gens, np.nanmean(m, axis=0), np.nanstd(m, axis=0)


def summarize(rows: list[dict]) -> list[dict]:
    """Final-generation mean/std per variant, plus the first generation anybody finished."""
    out = []
    for label in _labels(rows):
        sub = [r for r in rows if r["variant"] == label]
        last_gen = max(r["generation"] for r in sub)
        final = [r for r in sub if r["generation"] == last_gen]
        row = {"variant": label, "seeds": len(final), "generations": last_gen}
        for k in ("best_fitness", "best_so_far", "avg_fitness", "completion_rate", "best_lap",
                  "best_progress", "crash_rate"):
            vals = np.array([float(r[k]) for r in final])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                row[f"{k}_mean"] = float(np.nanmean(vals))
                row[f"{k}_std"] = float(np.nanstd(vals))
        firsts = []
        for seed in {r["seed"] for r in sub}:
            done = [r["generation"] for r in sub if r["seed"] == seed and r["completion_rate"] > 0]
            firsts.append(min(done) if done else np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row["first_finish_gen_mean"] = float(np.nanmean(firsts))
        out.append(row)
    return out


# --------------------------------------------------------------------- plotting


def _style(ax, title: str, xlabel: str = "Generation") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_curves(rows: list[dict], path: Path, metrics=DEFAULT_METRICS, title: str | None = None) -> Path:
    """One panel per metric: mean line ± std band across seeds, one colour per variant."""
    labels = _labels(rows)
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False)
    for ax, (metric, mtitle) in zip(axes[0], metrics):
        for i, label in enumerate(labels):
            c = COLORS[i % len(COLORS)]
            g, mean, std = curve(rows, label, metric)
            ax.plot(g, mean, color=c, linewidth=2, label=label)
            ax.fill_between(g, mean - std, mean + std, color=c, alpha=0.15, linewidth=0)
        _style(ax, mtitle)
        if metric == "completion_rate":
            ax.set_ylim(-0.02, 1.02)
    handles, leg_labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=min(len(labels), 6), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def run_experiment(name: str, variants: list[Variant], args: argparse.Namespace,
                   metrics=DEFAULT_METRICS, title: str | None = None) -> list[dict]:
    """run_grid + CSVs + curves.png under experiments/results/<args.out or name>/."""
    out_dir = results_dir(args.out or name)
    seeds = list(range(args.seeds))
    rows = run_grid(name, variants, seeds, args.gens, verbose=not args.quiet, out_dir=out_dir)
    plot_curves(rows, out_dir / "curves.png", metrics, title)
    print(f"[{name}] wrote {out_dir}/runs.csv, summary.csv, curves.png")
    return rows
