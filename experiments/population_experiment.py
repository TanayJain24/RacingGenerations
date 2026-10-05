"""Effect of population size on learning speed.

    python -m experiments.population_experiment --gens 30 --seeds 3 --track racetrack
"""
from __future__ import annotations

import copy

from experiments.runner import Variant, base_config, base_parser, run_experiment


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100, 250])
    args = p.parse_args(argv)
    base = base_config(args)
    variants = []
    for n in args.sizes:
        cfg = copy.deepcopy(base)
        cfg.evolution.population = n
        cfg.evolution.elite = min(cfg.evolution.elite, max(1, n // 10))
        variants.append(Variant(f"pop {n}", cfg))
    return run_experiment("population", variants, args, title=f"Population size · {args.track}")


if __name__ == "__main__":
    main()
