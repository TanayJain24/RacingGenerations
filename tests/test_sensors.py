import numpy as np
import pytest

from config import Config
from simulation import sensors
from simulation.environment import RaceSimulation
from simulation.tracks import TRACK_NAMES, load_track


def _straightest_index(track, window=30):
    """Index in the middle of the longest-ish straight (smallest |curvature| over a window)."""
    k = np.abs(track.curvature)
    ext = np.concatenate([k, k[:window]])
    score = np.convolve(ext, np.ones(window), mode="valid")[: track.n]
    return (int(np.argmin(score)) + window // 2) % track.n


@pytest.mark.parametrize("name", TRACK_NAMES)
def test_start_pose_has_zero_lateral(name):
    track = load_track(name)
    pos, _ = track.start_pose()
    idx = sensors.nearest_index_global(track, pos[None])
    s, lat = sensors.frenet(track, pos[None], idx)
    assert abs(lat[0]) < 1e-9
    assert idx[0] == track.start_index


def test_lateral_sign_and_magnitude():
    track = load_track("oval")
    i = 50
    pos = track.center[i] + 2.0 * track.normal[i]
    _, lat = sensors.frenet(track, pos[None], np.array([i]))
    assert lat[0] == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("name", ["large", "oval"])
def test_rays_on_straight(name):
    track = load_track(name)
    i = _straightest_index(track)
    pos = track.center[i][None]
    heading = np.array([track.heading[i]])
    angles = np.deg2rad([-90.0, 0.0, 90.0])
    max_len = 50.0
    d = sensors.cast_rays(track, pos, heading, np.array([i]), angles, max_len)[0]
    assert d[0] == pytest.approx(track.half_width, rel=0.05)   # right
    assert d[2] == pytest.approx(track.half_width, rel=0.05)   # left
    assert d[1] > 3 * track.half_width                          # straight ahead is open


@pytest.mark.parametrize("name", TRACK_NAMES)
def test_rays_bounded(name):
    cfg = Config()
    track = load_track(name)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, track.n, 64)
    pos = track.center[idx] + track.normal[idx] * rng.uniform(-0.9, 0.9, (64, 1)) * track.half_width
    heading = track.heading[idx] + rng.uniform(-0.5, 0.5, 64)
    angles = np.deg2rad(np.array(cfg.sensors.ray_angles_deg, dtype=float))
    d = sensors.cast_rays(track, pos, heading, idx, angles, cfg.sensors.ray_length)
    assert d.shape == (64, len(angles))
    assert np.all(d > 0)
    assert np.all(d <= cfg.sensors.ray_length)


def test_observation_shape_and_range():
    cfg = Config()
    sim = RaceSimulation(load_track("racetrack"), 5, cfg)
    obs = sim.observe()
    assert obs.shape == (5, sim.n_inputs)
    assert np.all(np.abs(obs) <= 1.0 + 1e-9)
    # at the start, centred and aligned
    lateral_col = len(cfg.sensors.ray_angles_deg) + 2
    np.testing.assert_allclose(obs[:, lateral_col], 0.0, atol=1e-9)
