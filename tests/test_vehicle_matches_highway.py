"""VehicleBatch must integrate exactly the same bicycle model as highway-env's Vehicle."""
import numpy as np
import pytest
from highway_env.vehicle.kinematics import Vehicle

from config import PhysicsConfig
from simulation.vehicle import VehicleBatch


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_batch_matches_highway_env(seed):
    rng = np.random.default_rng(seed)
    n, steps = 12, 100
    physics = PhysicsConfig(max_lateral_accel=None, drag=0.0)

    pos0 = rng.uniform(-50, 50, (n, 2))
    head0 = rng.uniform(-np.pi, np.pi, n)
    speed0 = rng.uniform(0.0, 5.0, n)

    batch = VehicleBatch(n, physics)
    batch.reset(pos0, head0)
    batch.speed[:] = speed0
    refs = [Vehicle(road=None, position=pos0[i].copy(), heading=float(head0[i]), speed=float(speed0[i]))
            for i in range(n)]

    active = np.ones(n, dtype=bool)
    for _ in range(steps):
        steering = rng.uniform(-physics.max_steering, physics.max_steering, n)
        # positive accelerations, small enough that speed stays below max_speed (30 m/s)
        accel = rng.uniform(0.0, 3.0, n)
        batch.step(steering, accel, active)
        for i, v in enumerate(refs):
            v.act({"steering": float(steering[i]), "acceleration": float(accel[i])})
            v.step(physics.dt)

    assert batch.speed.max() < physics.max_speed
    ref_pos = np.array([v.position for v in refs])
    ref_head = np.array([v.heading for v in refs])
    ref_speed = np.array([v.speed for v in refs])
    np.testing.assert_allclose(batch.position, ref_pos, rtol=0, atol=1e-9)
    np.testing.assert_allclose(batch.heading, ref_head, rtol=0, atol=1e-9)
    np.testing.assert_allclose(batch.speed, ref_speed, rtol=0, atol=1e-9)


def test_inactive_cars_are_frozen():
    physics = PhysicsConfig()
    batch = VehicleBatch(3, physics)
    batch.reset(np.zeros((3, 2)), np.zeros(3), speed=10.0)
    active = np.array([True, False, True])
    batch.step(np.zeros(3), np.ones(3), active)
    assert np.allclose(batch.position[1], 0.0)
    assert batch.speed[1] == 10.0
    assert batch.position[0, 0] > 0


def test_braking_never_reverses():
    batch = VehicleBatch(2, PhysicsConfig())
    batch.reset(np.zeros((2, 2)), np.zeros(2), speed=1.0)
    for _ in range(30):
        batch.step(np.zeros(2), np.full(2, -8.0), np.ones(2, dtype=bool))
    assert np.all(batch.speed >= 0)
    assert np.all(batch.speed == 0)
