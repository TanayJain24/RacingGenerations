"""Vectorised highway-env vehicle dynamics.

`highway_env.vehicle.kinematics.Vehicle.step` integrates a kinematic bicycle model one
vehicle at a time (~80 us per car per step, dominated by lane lookup). This module runs
the *same equations* for a whole population at once with NumPy, so a generation of 100
cars costs roughly what a single highway-env vehicle does.

With `max_lateral_accel=None` and `drag=0` the result matches highway-env exactly
(see tests/test_vehicle_matches_highway.py).
"""
from __future__ import annotations

import numpy as np

from highway_env.vehicle.kinematics import Vehicle as HighwayVehicle

from config import PhysicsConfig

LENGTH = HighwayVehicle.LENGTH   # 5.0 m
WIDTH = HighwayVehicle.WIDTH     # 2.0 m


class VehicleBatch:
    def __init__(self, n: int, physics: PhysicsConfig):
        self.cfg = physics
        self.position = np.zeros((n, 2))
        self.heading = np.zeros(n)
        self.speed = np.zeros(n)
        self.steering = np.zeros(n)      # last applied steering angle (rad)
        self.acceleration = np.zeros(n)  # last applied acceleration (m/s^2)

    def reset(self, position: np.ndarray, heading: np.ndarray, speed: float = 0.0) -> None:
        self.position[:] = position
        self.heading[:] = heading
        self.speed[:] = speed
        self.steering[:] = 0.0
        self.acceleration[:] = 0.0

    def step(self, steering: np.ndarray, acceleration: np.ndarray, active: np.ndarray) -> None:
        """Advance active vehicles by one dt.

        steering: rad, acceleration: m/s^2. Inactive (crashed / finished) cars are frozen.
        """
        cfg, dt = self.cfg, self.cfg.dt
        v = self.speed
        delta = np.clip(steering, -cfg.max_steering, cfg.max_steering)
        acc = acceleration - cfg.drag * v

        # highway-env clip_actions: never accelerate past MAX_SPEED
        acc = np.where(v > cfg.max_speed, np.minimum(acc, cfg.max_speed - v), acc)

        beta = np.arctan(0.5 * np.tan(delta))
        if cfg.max_lateral_accel is not None:
            # yaw rate = v sin(beta) / (L/2); lateral accel = v * yaw rate.
            limit = cfg.max_lateral_accel * (LENGTH / 2) / np.maximum(v * v, 1e-6)
            beta = np.clip(beta, -np.arcsin(np.minimum(limit, 1.0)), np.arcsin(np.minimum(limit, 1.0)))

        dpos = v[:, None] * np.column_stack([np.cos(self.heading + beta), np.sin(self.heading + beta)]) * dt
        dhead = v * np.sin(beta) / (LENGTH / 2) * dt
        new_speed = np.maximum(v + acc * dt, 0.0)  # brakes stop the car; no reversing

        m = active
        self.position[m] += dpos[m]
        self.heading[m] += dhead[m]
        self.speed[m] = new_speed[m]
        self.steering[m] = delta[m]
        self.acceleration[m] = acc[m]
