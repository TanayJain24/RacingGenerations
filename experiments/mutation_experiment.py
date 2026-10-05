"""Effect of the per-weight mutation rate on learning speed.

    python -m experiments.mutation_experiment --gens 30 --seeds 3 --track racetrack
"""
from __future__ import annotations

import copy

from experiments.runner import Variant, base_config, base_parser, run_experiment


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25])
    args = p.parse_args(argv)
    base = base_config(args)
    variants = []
    for r in args.rates:
        cfg = copy.deepcopy(base)
        cfg.evolution.mutation_rate = r
        variants.append(Variant(f"rate {r:g}", cfg))
    return run_experiment("mutation", variants, args, title=f"Mutation rate · {args.track}")


if __name__ == "__main__":
    main()
