# RacingGenerations

Cars that teach themselves to drive. Each car is a tiny neural network, nobody tells it how to steer,
and every generation the best drivers get bred into the next one. They start out driving straight into
the wall at the first corner and a hundred-odd generations later they're lapping tracks they've never seen.

![Best 10 drivers from generations 1, 15 and 150 on a track none of them trained on](docs/demo.gif)

<sub>Best 10 drivers from generation 1, 15 and 150, racing a track that never showed up in training. Yellow = finished the lap, red x = crashed.</sub>

The sequel moves all of this into a real 3D racing sim (TORCS): **[RacingGenerations-3D](https://github.com/TanayJain24/RacingGenerations-3D)**.

## The interesting result

My first version trained every car on the same track. It got really good at that track, and then
completely fell apart on any other one. It hadn't learned to drive, it had memorized a sequence of
turns.

So I changed one thing: every generation races on a brand-new randomly generated track. Same algorithm,
same network, same number of generations. Then I took the best driver from each run and put it on
10 tracks it had never seen:

| Trained on | Finished the held-out track | Avg. progress |
|---|---|---|
| one fixed track | 0 / 10 | 28% |
| a new random track every generation | **9 / 10** | **92%** |
| POET-style curriculum (difficulty goes up as they get better) | 8 / 10 | 87% |
| POET, but reusing the same tracks each generation | 0 / 10 | 16–25% |

![Progress on held-out tracks, fixed vs random training](docs/heldout.png)

Caveat: that's one seed per row, so it's a demo, not a paper. You can rerun it with more seeds:
`python -m experiments.curriculum_experiment --gens 150 --seeds 10`.

The one track the random-trained driver can't do is `technical`. It's a lot tighter than anything the
generator makes, which is probably the next thing to fix.

## The dashboard

![Live training dashboard](docs/dashboard.png)

`python main.py` opens a dashboard at `localhost:8000` where you can watch training live. Things I ended
up using the most while building this:

- **Replay any generation.** Click a tile at the bottom and the whole generation re-races exactly how it did (the sim is deterministic).
- **Click a car** to see its 15 sensor inputs, its network lighting up, and what it decided to do with steering/throttle/brake.
- **Rewards tab.** Every term in the fitness function with an editable weight. Most of my bugs were reward bugs, so this tab exists for a reason.
- **Lab tab.** Switch between GA / MAP-Elites / NEAT and fixed / random / POET tracks without restarting.

## How it works

**The car.** Kinematic bicycle model from [highway-env](https://github.com/Farama-Foundation/HighwayEnv).
Stepping highway-env vehicles one at a time costs about 80 µs per car per step, which is way too slow
for 100 cars × hundreds of generations. So `simulation/vehicle.py` runs the same equations for the whole
population in one NumPy call. There's a test (`tests/test_vehicle_matches_highway.py`) that checks it
matches highway-env to 1e-9. I added an optional grip limit, so taking a corner too fast actually
sends you wide and braking matters, plus some drag.

**What the car sees** (15 inputs): 9 distance rays to the track edge, speed, heading error, how far it is
from the centre line, and the track angle 8 / 20 / 40 m ahead so it can see corners coming.

**The brain.** `15 → 16 → 16 → 3` with tanh, 579 weights. Outputs are steering, throttle and brake.
The genome is just the flat weight vector, so the whole population is one `(100, 579)` matrix and a
forward pass is one `einsum` per layer.

**Fitness.** Mostly distance travelled, a big bonus for finishing a lap, a bonus for time left on the
clock, and penalties for crashing, getting stuck, driving the wrong way, and jerky steering. All the
weights live in `config.py`.

**Evolution.** Top 5 survive unchanged, only the top 20% get to reproduce, tournament selection,
uniform crossover on 25% of children, gaussian mutation on ~10% of weights.

### Other algorithms I tried

- **MAP-Elites.** Instead of one best car, it keeps the best car for every driving style (fast vs. slow, hugs the centre vs. uses the whole track). It's fun to click through the map in the Lab tab.
- **NEAT.** Evolves the network structure too, not just the weights.
- **Layer evolution.** Mutations can add or remove whole layers and neurons. Something I didn't expect: starting from one hidden layer of 8, evolution deleted *every* hidden layer within ~20 generations, even with no size penalty, and settled on a straight sensors → controls network with 48 weights. With these sensors, steering is basically a weighted sum of the inputs.

## Running it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py                      # dashboard on localhost:8000
.venv/bin/python main.py --algorithm neat --track-mode poet --port 8001
```

Headless:

```python
from config import Config
from evolution.evolution import Trainer

cfg = Config()
cfg.race.track_mode = "random"      # or "fixed", "poet"
t = Trainer(cfg, seed=0)
for stats in t.run(30):
    print(stats.generation, stats.best_fitness, stats.completion_rate)
t.save("saved_models/run.npz")
```

Experiments (they write CSVs and plots to `experiments/results/`):

```bash
.venv/bin/python -m experiments.mutation_experiment   --gens 30 --seeds 3
.venv/bin/python -m experiments.population_experiment --gens 30 --seeds 3
.venv/bin/python -m experiments.algorithm_comparison  --gens 30 --seeds 3   # GA vs random search
.venv/bin/python -m experiments.curriculum_experiment --gens 150
```

Tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest tests -q`

## Layout

```
config.py        every tunable number
main.py          starts the dashboard
simulation/      tracks, batched vehicle physics, sensors, the race loop
ai/              network layouts, NEAT + layered networks, driver outputs
evolution/       GA, MAP-Elites, NEAT, layer evolution, POET, fitness, selection/mutation/crossover
visualization/   dashboard server + frontend
experiments/     headless experiment scripts
tests/           pytest
```

## What's next

- Car-to-car collisions so they actually have to race each other, not just the clock
- Train PPO on the same tracks and compare it with the GA on sample efficiency and lap times

## License

MIT
