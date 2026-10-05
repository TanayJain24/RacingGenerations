"""Evolutionary AI Racing — start the local web dashboard.

    .venv/bin/python main.py                 # http://localhost:8000
    .venv/bin/python main.py --track oval --population 60 --port 8001
"""
import argparse

from config import Config
from simulation.tracks import TRACK_NAMES
from visualization.server import serve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="racetrack", choices=TRACK_NAMES)
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    cfg = Config()
    cfg.race.track = a.track
    if a.population:
        cfg.evolution.population = a.population
    serve(cfg, a.host, a.port, a.seed)


if __name__ == "__main__":
    main()
