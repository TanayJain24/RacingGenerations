"""Speed-focused vs safety-focused vs balanced fitness functions.

Fitness values are not comparable across presets (different weights), so compare the
completion-rate and best-lap panels; the fitness panel only shows each run converging.

    python -m experiments.fitness_experiment --gens 30 --seeds 3 --track racetrack
"""
from __future__ import annotations

import copy
from dataclasses import replace

from config import FitnessConfig
from experiments.runner import Variant, base_config, base_parser, run_experiment

PRESETS = {
    "balanced": FitnessConfig(),
    "speed-focused": replace(FitnessConfig(), time_bonus=40.0, avg_speed=8.0, crash_penalty=20.0,
                             steering_penalty=5.0, brake_penalty=0.0),
    "safety-focused": replace(FitnessConfig(), time_bonus=5.0, avg_speed=0.5, crash_penalty=200.0,
                              steering_penalty=60.0, brake_penalty=2.0),
}


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    args = p.parse_args(argv)
    base = base_config(args)
    variants = []
    for name in args.presets:
        cfg = copy.deepcopy(base)
        cfg.fitness = copy.deepcopy(PRESETS[name])
        variants.append(Variant(name, cfg))
    metrics = [("completion_rate", "Completion rate"), ("best_lap", "Best lap (s)"),
               ("crash_rate", "Crash rate"), ("best_fitness", "Best fitness (own scale)")]
    return run_experiment("fitness", variants, args, metrics, title=f"Fitness presets · {args.track}")


if __name__ == "__main__":
    main()
