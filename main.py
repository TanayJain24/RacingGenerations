"""Evolutionary AI Racing — start the local web dashboard.

    .venv/bin/python main.py                       # new random track every generation (default)
    .venv/bin/python main.py --track racetrack     # always train on one fixed track
    .venv/bin/python main.py --track-mode poet --algorithm neat --port 8001
"""
import argparse

from config import Config
from evolution.algorithms import ALGORITHMS
from evolution.curriculum import CURRICULA
from simulation.tracks import TRACK_NAMES
from visualization.server import serve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=TRACK_NAMES, help="train on this one track (implies --track-mode fixed)")
    p.add_argument("--track-mode", choices=list(CURRICULA), help="fixed / random (default) / poet")
    p.add_argument("--difficulty", type=float, help="difficulty of random tracks, 0-1 (default 0.4)")
    p.add_argument("--algorithm", choices=list(ALGORITHMS), help="ga (default) / map_elites / neat")
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    cfg = Config()
    if a.track:
        cfg.race.track = a.track
        cfg.race.track_mode = "fixed"
    if a.track_mode:
        cfg.race.track_mode = a.track_mode
    if a.difficulty is not None:
        cfg.race.random_difficulty = a.difficulty
    if a.algorithm:
        cfg.evolution.algorithm = a.algorithm
    if a.population:
        cfg.evolution.population = a.population
    serve(cfg, a.host, a.port, a.seed)


if __name__ == "__main__":
    main()
