"""Vectorised sensors: progress along the track, ray casts and curvature preview.

All functions work on a whole batch of cars at once and only look at the part of the
track near each car (a window of centre-line indices), which keeps them O(cars).
"""
from __future__ import annotations

import numpy as np

from simulation.tracks import Track


def nearest_index(track: Track, pos: np.ndarray, prev_idx: np.ndarray,
                  back: int = 8, ahead: int = 16) -> np.ndarray:
    """Nearest centre-line sample, searched in a window around the previous one."""
    win = (prev_idx[:, None] + np.arange(-back, ahead + 1)[None, :]) % track.n
    d = np.sum((track.center[win] - pos[:, None, :]) ** 2, axis=2)
    return win[np.arange(len(pos)), np.argmin(d, axis=1)]


def nearest_index_global(track: Track, pos: np.ndarray) -> np.ndarray:
    d = np.sum((track.center[None, :, :] - pos[:, None, :]) ** 2, axis=2)
    return np.argmin(d, axis=1)


def frenet(track: Track, pos: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(arc length s in [0, L), signed lateral offset; + = left of centre)."""
    rel = pos - track.center[idx]
    along = np.sum(rel * track.tangent[idx], axis=1)
    lateral = np.sum(rel * track.normal[idx], axis=1)
    s = (idx * track.spacing + along) % track.length
    return s, lateral


def cast_rays(track: Track, pos: np.ndarray, heading: np.ndarray, idx: np.ndarray,
              angles: np.ndarray, max_len: float) -> np.ndarray:
    """Distance from each car to the track edge along each ray, shape (cars, rays)."""
    n_ahead = int(max_len / track.spacing) + 6
    win = (idx[:, None] + np.arange(-12, n_ahead)[None, :]) % track.n          # (C, W)
    left, right = track.left, track.right
    p = np.concatenate([left[win[:, :-1]], right[win[:, :-1]]], axis=1)        # (C, S, 2)
    e = np.concatenate([left[win[:, 1:]] - left[win[:, :-1]],
                        right[win[:, 1:]] - right[win[:, :-1]]], axis=1)      # (C, S, 2)

    a = heading[:, None] + angles[None, :]                                     # (C, K)
    d = np.stack([np.cos(a), np.sin(a)], axis=-1)                              # (C, K, 2)

    po = (p - pos[:, None, :])[:, None, :, :]                                  # (C, 1, S, 2)
    dd = d[:, :, None, :]                                                      # (C, K, 1, 2)
    ee = e[:, None, :, :]                                                      # (C, 1, S, 2)
    denom = dd[..., 0] * ee[..., 1] - dd[..., 1] * ee[..., 0]                  # (C, K, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (po[..., 0] * ee[..., 1] - po[..., 1] * ee[..., 0]) / denom
        u = (po[..., 0] * dd[..., 1] - po[..., 1] * dd[..., 0]) / denom
    hit = (np.abs(denom) > 1e-9) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, max_len)
    return np.minimum(t.min(axis=2), max_len)


def lookahead_heading(track: Track, heading: np.ndarray, idx: np.ndarray,
                      distances: np.ndarray) -> np.ndarray:
    """Angle between the car's heading and the track direction `d` metres ahead."""
    ahead = (idx[:, None] + (distances / track.spacing).astype(int)[None, :]) % track.n
    return np.angle(np.exp(1j * (track.heading[ahead] - heading[:, None])))
