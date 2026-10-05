"""RaceSimulation: a whole population racing on one track, stepped in lock-step.

Cars are "ghosts" (no car-to-car collisions), so every driver is evaluated on identical
conditions and training and the live visualisation are literally the same simulation.
"""
from __future__ import annotations

import numpy as np

from config import Config
from simulation import sensors
from simulation.tracks import Track
from simulation.vehicle import VehicleBatch

# status codes
RACING, CRASHED, STUCK, WRONG_WAY, FINISHED, TIMEOUT = range(6)
STATUS_NAMES = ["racing", "crashed", "stuck", "wrong way", "finished", "timeout"]


def n_inputs_for(cfg: Config) -> int:
    """Rays + speed + heading error + lateral offset + curvature look-aheads."""
    return len(cfg.sensors.ray_angles_deg) + 3 + len(cfg.sensors.lookahead)


class RaceSimulation:
    def __init__(self, track: Track, n_cars: int, cfg: Config, rng: np.random.Generator | None = None):
        self.track = track
        self.cfg = cfg
        self.n = n_cars
        self.rng = rng or np.random.default_rng()
        self.cars = VehicleBatch(n_cars, cfg.physics)
        self.ray_angles = np.deg2rad(np.array(cfg.sensors.ray_angles_deg, dtype=float))
        self.lookahead = np.array(cfg.sensors.lookahead, dtype=float)
        self.reset()

    # ------------------------------------------------------------------ setup

    @property
    def n_inputs(self) -> int:
        return n_inputs_for(self.cfg)

    def reset(self) -> None:
        n, track = self.n, self.track
        pos, head = track.start_pose()
        positions = np.repeat(pos[None, :], n, axis=0)
        if self.cfg.race.start_jitter > 0:
            off = self.rng.uniform(-1, 1, n) * self.cfg.race.start_jitter
            positions += off[:, None] * track.normal[track.start_index]
        self.cars.reset(positions, np.full(n, head))
        self.time = 0.0
        self.steps = 0
        self.idx = sensors.nearest_index_global(track, positions)
        self.start_s, _ = sensors.frenet(track, positions, self.idx)
        self.last_s = self.start_s.copy()
        self.progress = np.zeros(n)          # metres along the track since the start
        self.best_progress = np.zeros(n)
        self.lateral = np.zeros(n)
        self.status = np.full(n, RACING)
        self.end_time = np.full(n, np.nan)
        self.lap_times: list[list[float]] = [[] for _ in range(n)]
        self.laps = np.zeros(n, dtype=int)
        self._last_lap_time = np.zeros(n)
        # stuck detection: progress checkpoint every `stuck_time` seconds
        self._check_progress = np.zeros(n)
        self._check_time = 0.0
        # accumulators for fitness
        self.speed_sum = np.zeros(n)
        self.steer_change_sum = np.zeros(n)
        self.brake_sum = np.zeros(n)
        self.lateral_abs_sum = np.zeros(n)   # for the "racing line" behaviour descriptor
        self.alive_steps = np.zeros(n)
        self.last_action = np.zeros((n, 3))
        self.rays = np.full((n, len(self.ray_angles)), self.cfg.sensors.ray_length)

    # ------------------------------------------------------------ simulation

    @property
    def active(self) -> np.ndarray:
        return self.status == RACING

    @property
    def done(self) -> bool:
        return not self.active.any() or self.time >= self.cfg.race.max_time

    def observe(self) -> np.ndarray:
        """Neural-network inputs for every car, shape (n, n_inputs), roughly in [-1, 1].

        Only racing cars are sensed; finished/crashed rows are left at zero.
        """
        c, s = self.cars, self.cfg.sensors
        m = self.active
        obs = np.zeros((self.n, self.n_inputs))
        if not m.any():
            return obs
        pos, head, idx = c.position[m], c.heading[m], self.idx[m]
        self.rays[m] = sensors.cast_rays(self.track, pos, head, idx, self.ray_angles, s.ray_length)
        head_err = np.angle(np.exp(1j * (head - self.track.heading[idx])))
        ahead = sensors.lookahead_heading(self.track, head, idx, self.lookahead)
        obs[m] = np.column_stack([
            self.rays[m] / s.ray_length,
            c.speed[m] / self.cfg.physics.max_speed,
            np.sin(head_err),
            self.lateral[m] / self.track.half_width,
            np.sin(ahead),
        ])
        return obs

    def step(self, actions: np.ndarray) -> None:
        """actions: (n, 3) = steering in [-1, 1], throttle in [0, 1], brake in [0, 1]."""
        cfg, track = self.cfg, self.track
        act = self.active
        steer, throttle, brake = actions[:, 0], actions[:, 1], actions[:, 2]
        accel = throttle * cfg.physics.max_acceleration - brake * cfg.physics.max_braking
        self.cars.step(steer * cfg.physics.max_steering, accel, act)
        self.time += cfg.physics.dt
        self.steps += 1

        # bookkeeping for fitness
        self.speed_sum[act] += self.cars.speed[act]
        self.steer_change_sum[act] += np.abs(steer - self.last_action[:, 0])[act]
        self.brake_sum[act] += brake[act]
        self.alive_steps[act] += 1
        self.last_action[act] = actions[act]

        # progress along the track
        pos = self.cars.position
        self.idx[act] = sensors.nearest_index(track, pos[act], self.idx[act])
        s, lat = sensors.frenet(track, pos, self.idx)
        ds = (s - self.last_s + track.length / 2) % track.length - track.length / 2
        self.progress[act] += ds[act]
        self.last_s[act] = s[act]
        self.lateral[act] = lat[act]
        self.lateral_abs_sum[act] += np.abs(lat[act]) / track.half_width
        self.best_progress = np.maximum(self.best_progress, self.progress)

        # laps
        lap_now = np.floor(self.progress / track.length).astype(int)
        new_lap = act & (lap_now > self.laps)
        for i in np.flatnonzero(new_lap):
            self.lap_times[i].append(self.time - self._last_lap_time[i])
            self._last_lap_time[i] = self.time
        self.laps = np.where(act, np.maximum(self.laps, lap_now), self.laps)

        # terminations
        race = cfg.race
        off = act & (np.abs(lat) > track.half_width + race.offtrack_margin)
        self._end(off, CRASHED)
        wrong = self.active & (self.progress < self.best_progress - race.wrong_way_distance)
        self._end(wrong, WRONG_WAY)
        fin = self.active & (self.laps >= race.laps)
        self._end(fin, FINISHED)
        if self.time - self._check_time >= race.stuck_time:
            stuck = self.active & (self.progress - self._check_progress < race.stuck_distance)
            self._end(stuck, STUCK)
            self._check_progress = self.progress.copy()
            self._check_time = self.time
        if self.time >= race.max_time:
            self._end(self.active, TIMEOUT)

    def _end(self, mask: np.ndarray, status: int) -> None:
        if mask.any():
            self.status[mask] = status
            self.end_time[mask] = self.time

    # --------------------------------------------------------------- results

    def behaviour(self) -> np.ndarray:
        """(n, 2): average speed while racing (m/s), average |offset from centre| / half-width."""
        steps = np.maximum(self.alive_steps, 1)
        return np.column_stack([self.speed_sum / steps, self.lateral_abs_sum / steps])

    def best_lap_times(self) -> np.ndarray:
        return np.array([min(t) if t else np.nan for t in self.lap_times])

    def finish_times(self) -> np.ndarray:
        return np.where(self.status == FINISHED, self.end_time, np.nan)
