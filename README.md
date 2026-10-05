# Racing Generations

An evolutionary AI racing simulator. A population of cars, each driven by a small neural
network, races on a track; an evolutionary algorithm breeds the best drivers into the next
generation. Over a few dozen generations the cars go from crashing at the first corner to
lapping the circuit cleanly.

Three algorithms and three training regimes can be mixed freely:

| Algorithm | What evolves |
|---|---|
| **Genetic algorithm** (default) | weights of a fixed `15 → 16 → 16 → 3` network; elitism, tournament selection, crossover, mutation |
| **MAP-Elites** | the best driver for every *driving style* (average speed × distance from the centre line) — a map of different solutions, not one winner |
| **NEAT** | the network's *structure* (neurons and connections) as well as its weights, with speciation |
| **Layer evolution** | a layered network whose shape evolves: mutations **add / remove whole layers** and **add / remove neurons** (new neurons start with zero output weights, new layers near identity, removed layers are spliced as W₁·W₂); a small complexity penalty favours smaller brains |

| Track mode | Each generation races on |
|---|---|
| **fixed** | the same track (drivers can memorise it) — `--track racetrack` |
| **random** (default) | a brand-new procedurally generated track every generation (half clockwise), so drivers must learn to *drive* |
| **poet** | a POET-style curriculum: difficulty levels are added when the drivers solve the current ones, but only if a new level is neither impossible nor trivial for the best drivers (POET's "minimal criterion"); every generation races a fresh layout at each level |

**Observation (layer evolution):** starting from one hidden layer of 8 neurons on random tracks,
evolution removed *every* hidden layer within ~20 generations — even with the complexity penalty
set to 0 — converging on a direct sensors → controls network (48 weights). For these sensors,
steering is close to a weighted sum of the inputs. Set `LayersConfig.min_layers` to force depth.

### Key result: memorising vs. learning to drive

GA, population 100, 150 generations, then the best driver races alone on 10 tracks it never
saw (the other 4 built-in tracks + 6 generated ones, difficulty 0.2–0.7):

| Trained on | Finished held-out tracks | Average progress |
|---|---|---|
| the racetrack only (`fixed`) | 0 % | 28 % |
| new random tracks every generation (`random`) | **90 %** | **92 %** |
| POET curriculum (`poet`, fresh layouts per difficulty level) | 80 % | 87 % |
| POET with the *same* tracks every generation (`fresh_tracks=False`, 120 gens, 2 seeds) | 0 % | 16–25 % |

Single seed per row — treat these as a demonstration, not a statistical result. `python -m experiments.curriculum_experiment --gens 150 --seeds 10` reproduces it with more seeds.

## Design: highway-env tracks + a vectorised highway-env bicycle model

- **Tracks** are [highway-env](https://github.com/Farama-Foundation/HighwayEnv) `RoadNetwork`s:
  the three built-in racetracks (`racetrack`, `oval`, `large`) are used as-is, and the custom
  tracks (`hairpins`, `technical`, `random`) are built from highway-env `PolyLaneFixedWidth`
  lanes. Each network is sampled once into a closed, uniformly spaced centre line (tangents,
  normals, curvature, half-width) so sensors and progress tracking run as NumPy array maths.
- **Vehicle dynamics** are highway-env's kinematic bicycle model
  (`highway_env.vehicle.kinematics.Vehicle.step`), but stepped for the whole population in one
  NumPy call (`simulation/vehicle.py`). Stepping highway-env vehicles one by one costs
  ~80 µs per car per step (mostly lane lookup); the batched version runs the same equations
  for 100 cars in about the time of one. `tests/test_vehicle_matches_highway.py` checks that,
  with `max_lateral_accel=None` and `drag=0`, the batch matches highway-env to 1e-9.
- Two optional additions on top of highway-env, both in `PhysicsConfig`: a **grip limit**
  (`max_lateral_accel`, so cars that take a corner too fast run wide and braking matters) and
  linear **drag**.
- Cars are "ghosts" (no car-to-car collisions), so every driver gets identical conditions and
  the live view shows the actual training run.

## Install

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python main.py
```

This starts a local web dashboard at <http://localhost:8000>:

- **Live race** of the whole population; colour cars by performance, origin (elite / mutant /
  crossover), family lineage or speed.
- **Generation tiles** under the track: click any generation to replay all of its cars exactly
  as they raced (deterministic replays), or only its best driver; compare generations.
- **Overview** — stats, fitness and lap-time charts (log-scale generations), speed & controls.
- **Generations** — table of every generation.
- **Car** — click any car: its 15 sensor inputs, a live diagram of its network (fixed or NEAT),
  its steering / throttle / brake decision, its parents and its score breakdown.
- **Rewards** — every fitness term in plain English, editable weights, a worked example and
  where the points came from each generation.
- **Lab** — switch algorithm (GA / MAP-Elites / NEAT) and track mode (fixed / random / POET);
  the MAP-Elites archive map (click a cell to watch that driving style), NEAT species,
  the POET curriculum, and a one-click generalisation test on 9 tracks.

Headless training from Python:

```python
from config import Config
from evolution.evolution import Trainer

cfg = Config()
cfg.evolution.algorithm = "ga"        # or "map_elites", "neat", "layers"
cfg.race.track_mode = "random"        # or "fixed", "poet"
t = Trainer(cfg, seed=0)
for stats in t.run(30):
    print(stats.generation, stats.best_fitness, stats.completion_rate, stats.best_lap)
t.save("saved_models/run.npz")
```

## Architecture

```
config.py                 every tunable number (Physics/Sensor/Network/Fitness/Evolution/Race configs)
main.py                   entry point: web dashboard
simulation/
  tracks.py               highway-env road networks -> sampled Track geometry; track specs
                          ("racetrack", "random:42:0.35"), procedural generator with difficulty
  vehicle.py              VehicleBatch: vectorised highway-env bicycle model
  sensors.py              ray casts, Frenet (progress / lateral offset), curvature look-ahead
  environment.py          RaceSimulation: whole population in lock-step, terminations, lap timing
ai/
  neural_network.py       NetworkLayout: flat genome <-> layers, batched forward pass
  driver.py               network outputs -> steering / throttle / brake
  policy.py               Policy interface (act / subset / graph / node_values), MLPPolicy, MultiPolicy
  neat_network.py         NEATPolicy: batched evaluation of variable-topology networks
  layered_network.py      LayeredGenome (structural edits) + LayeredPolicy (mixed shapes, batched)
  genome.py               save/load a single genome
evolution/
  evolution.py            Race (sim + Policy), Trainer (generations over 1+ tracks, stats, replays, save/load)
  algorithms.py           Algorithm interface, GeneticAlgorithm, make_algorithm()
  map_elites.py           MAP-Elites archive over (speed, racing line)
  neat.py                 NEAT genomes, speciation, innovation tracking
  layer_evolution.py      GA over networks that add/remove layers and neurons
  curriculum.py           which tracks each generation races: fixed / random
  poet.py                 POET-style track curriculum with a minimal criterion
  population.py           fitness function, GA next_generation() with lineage
  selection.py            rank, tournament
  mutation.py             gaussian mutation
  crossover.py            uniform and per-neuron crossover
visualization/            web dashboard (server + frontend)
experiments/              headless experiment scripts + shared runner
tests/                    pytest suite
```

## The driver network

Default layout `15 → 16 → 16 → 3` (579 weights), tanh activations. A genome is the flat weight
vector; a population is a `(P, n_params)` matrix evaluated with one `einsum` per layer.

**Inputs** (all roughly in [-1, 1]):

| # | Input |
|---|---|
| 9 | ray distances to the track edge at -90, -50, -25, -10, 0, 10, 25, 50, 90° (÷ 50 m ray length) |
| 1 | speed ÷ max speed |
| 1 | sin(heading error relative to the track direction) |
| 1 | lateral offset from the centre line ÷ half-width |
| 3 | sin(angle to the track direction 8 / 20 / 40 m ahead) — curvature preview |

**Outputs**: steering in [-1, 1] (× 45°), throttle = (out+1)/2 in [0, 1] (× 5 m/s²),
brake = max(out, 0) (× 8 m/s²).

A car's race ends when it leaves the track (`crashed`), gains less than 4 m in 3 s (`stuck`),
falls 8 m behind its best progress (`wrong way`), finishes its laps, or hits the 60 s limit.

## Fitness

Weighted sum (weights in `FitnessConfig`):

| Term | Default weight |
|---|---|
| forward progress (per metre) | +1 |
| completed lap | +500 |
| seconds left on the clock at the finish | +15 |
| average speed while alive (per m/s) | +3 |
| crashed (left the track) | -60 |
| stuck / wrong way | -60 |
| mean change in steering per step (jerkiness) | -30 |
| mean brake input | -10 |

## Genetic algorithm

Per generation (`evolution/population.py::next_generation`):

1. **Elitism** — the top 5 genomes are copied unchanged (so the best fitness never drops on a
   deterministic track).
2. **Survivors** — only the top 20% may reproduce.
3. **Tournament selection** (size 3) among survivors picks the parents.
4. **Uniform crossover** for 25% of children (each weight from either parent).
5. **Gaussian mutation** — each weight is perturbed by N(0, 0.25) with probability 0.10.

## Experiments

All scripts run headless, write CSVs and PNGs to `experiments/results/<name>/`, and share
`--gens`, `--seeds`, `--track`, `--track-mode` (default `fixed`; `random` = a new track every generation), `--population`, `--max-time`, `--laps`, `--out`, `--quiet`:

```bash
.venv/bin/python -m experiments.mutation_experiment   --gens 30 --seeds 3   # rates 0.01/0.05/0.10/0.25
.venv/bin/python -m experiments.population_experiment --gens 30 --seeds 3   # 20/50/100/250 cars
.venv/bin/python -m experiments.fitness_experiment    --gens 30 --seeds 3   # speed / safety / balanced
.venv/bin/python -m experiments.algorithm_comparison  --gens 30 --seeds 3   # GA vs random search
.venv/bin/python -m experiments.generalization --track racetrack --gens 40 --seeds 3
.venv/bin/python -m experiments.curriculum_experiment --gens 150            # fixed vs random vs POET, held-out tracks
.venv/bin/python -m experiments.curriculum_experiment --algorithm neat --gens 100
```

- `runs.csv` — every `GenerationStats` row per variant × seed (plus `best_so_far`).
- `summary.csv` — final-generation mean/std per variant and the first generation anyone finished.
- `curves.png` — mean ± std across seeds of best fitness, completion rate and best lap.
- `generalization` trains on one track, then replays the best genome of selected generations
  (`--checkpoints`) and the best of the final population on every track: `table.csv`,
  `summary.csv`, `heatmap.png` (completion and progress per track).

Write your own grid with `experiments.runner.Variant` + `run_grid` / `plot_curves`.

## Tests

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests -q
```

Covers highway-env equivalence of the vehicle model, track geometry, sensors, the GA operators,
learning progress of `Trainer` with a fixed seed, deterministic replays and save/load.

## Roadmap

- **Car-to-car collisions** — real racing with overtaking instead of ghost cars.
- **RL comparison** — train a PPO/SAC agent on the same highway-env tracks and compare sample
  efficiency and lap times with the GA.
