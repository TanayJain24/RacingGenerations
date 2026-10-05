"""Genetic algorithm vs random search (a fresh random population every generation).

Both evaluate the same number of networks per generation; the plot shows the best
fitness found so far.

    python -m experiments.algorithm_comparison --gens 30 --seeds 3 --track racetrack
"""
from __future__ import annotations

from evolution.evolution import Trainer
from experiments.runner import Variant, base_config, base_parser, run_experiment


class RandomSearchTrainer(Trainer):
    """Same evaluation as Trainer, but each new generation is sampled from scratch."""

    def _end_generation(self):
        stats = super()._end_generation()          # records stats / best genomes
        self.genomes = self.layout.random_genomes(self.cfg.evolution.population, self.rng)
        self._start_race()
        return stats


def main(argv=None):
    args = base_parser(__doc__.splitlines()[0]).parse_args(argv)
    cfg = base_config(args)
    variants = [Variant("genetic algorithm", cfg), Variant("random search", cfg, RandomSearchTrainer)]
    metrics = [("best_so_far", "Best fitness so far"), ("completion_rate", "Completion rate"),
               ("best_progress", "Best progress (fraction of race)")]
    return run_experiment("algorithm", variants, args, metrics, title=f"GA vs random search · {args.track}")


if __name__ == "__main__":
    main()
