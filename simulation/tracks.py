"""Race tracks.

Every track is a highway-env `RoadNetwork`. The three built-in highway-env racetracks
are used as-is; the custom tracks are built from highway-env `PolyLaneFixedWidth` lanes.

For fast vectorised simulation each network is then sampled into a `Track`: a closed,
uniformly spaced centre line with tangents, normals, curvature and a half-width. All
sensors, progress tracking and off-track checks run on this geometry with NumPy.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

import gymnasium as gym  # noqa: E402
import highway_env  # noqa: E402,F401  (registers the envs)
from highway_env.road.lane import LineType, PolyLaneFixedWidth  # noqa: E402
from highway_env.road.road import RoadNetwork  # noqa: E402

LANE_WIDTH = 5.0
SAMPLE_SPACING = 1.0  # metres between centre-line samples


# --------------------------------------------------------------------------- geometry


@dataclass
class Track:
    name: str
    description: str
    network: RoadNetwork
    center: np.ndarray      # (N, 2)
    tangent: np.ndarray     # (N, 2) unit
    normal: np.ndarray      # (N, 2) unit, pointing left of the driving direction
    heading: np.ndarray     # (N,)
    curvature: np.ndarray   # (N,) signed, 1/m (positive = turning left)
    half_width: float
    spacing: float
    start_index: int = 5
    spec: str = ""          # how to rebuild it: "racetrack", "random:7", "random:42:0.35" (see load_track_spec)

    @property
    def n(self) -> int:
        return len(self.center)

    @property
    def length(self) -> float:
        return self.n * self.spacing

    @property
    def left(self) -> np.ndarray:
        return self.center + self.normal * self.half_width

    @property
    def right(self) -> np.ndarray:
        return self.center - self.normal * self.half_width

    def start_pose(self) -> tuple[np.ndarray, float]:
        i = self.start_index
        return self.center[i].copy(), float(self.heading[i])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = np.vstack([self.left, self.right])
        return pts.min(axis=0), pts.max(axis=0)


def _resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(round(s[-1] / spacing)), 8)
    targets = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(targets, s, closed[:, 0]), np.interp(targets, s, closed[:, 1])])


def _smooth_closed(points: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return points
    k = np.ones(window) / window
    pad = window
    ext = np.vstack([points[-pad:], points, points[:pad]])
    out = np.column_stack([np.convolve(ext[:, d], k, mode="same") for d in range(points.shape[1])])
    return out[pad:-pad]


def track_from_centerline(name, description, network, points, half_width, smooth=7) -> Track:
    pts = _resample_closed(points, SAMPLE_SPACING)
    pts = _smooth_closed(pts, smooth)
    pts = _resample_closed(pts, SAMPLE_SPACING)
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    t = nxt - prv
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    heading = np.arctan2(t[:, 1], t[:, 0])
    dh = np.angle(np.exp(1j * (np.roll(heading, -1) - np.roll(heading, 1))))
    curvature = dh / (2 * SAMPLE_SPACING)
    curvature = _smooth_closed(curvature[:, None], 5)[:, 0]
    return Track(name, description, network, pts, t, normal, heading, curvature,
                 float(half_width), SAMPLE_SPACING)


def track_from_network(name: str, description: str, network: RoadNetwork, start: str = "a") -> Track:
    """Walk the closed loop of a highway-env road network and average its lanes."""
    points, node, visited, n_lanes = [], start, set(), 1
    while node not in visited:
        visited.add(node)
        nxt = next(iter(network.graph[node]))
        lanes = network.graph[node][nxt]
        n_lanes = len(lanes)
        n = int(np.ceil(max(l.length for l in lanes) / 0.5))
        for f in np.arange(n) / n:
            points.append(np.mean([l.position(f * l.length, 0.0) for l in lanes], axis=0))
        node = nxt
    width = sum(l.width_at(0) for l in network.graph[start][next(iter(network.graph[start]))])
    return track_from_centerline(name, description, network, np.array(points), width / 2)


# ------------------------------------------------------------------- custom networks


def _catmull_rom_closed(ctrl: np.ndarray, samples_per_seg: int = 24) -> np.ndarray:
    out = []
    n = len(ctrl)
    for i in range(n):
        p0, p1, p2, p3 = ctrl[i - 1], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        for t in np.linspace(0, 1, samples_per_seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def network_from_centerline(points: np.ndarray, n_lanes: int = 2, chunks: int = 12,
                            lane_width: float = LANE_WIDTH) -> RoadNetwork:
    """Build a closed highway-env RoadNetwork of PolyLaneFixedWidth lanes around a centre line."""
    pts = _resample_closed(points, 1.0)
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    net = RoadNetwork()
    bounds = np.linspace(0, len(pts), chunks + 1).astype(int)
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"]
    for c in range(chunks):
        idx = np.arange(bounds[c], bounds[c + 1] + 1) % len(pts)
        for lane in range(n_lanes):
            offset = (lane - (n_lanes - 1) / 2) * lane_width
            lane_pts = pts[idx] + normal[idx] * offset
            lt = (LineType.CONTINUOUS if lane == 0 else LineType.STRIPED,
                  LineType.CONTINUOUS if lane == n_lanes - 1 else LineType.NONE)
            net.add_lane(names[c], names[(c + 1) % chunks],
                         PolyLaneFixedWidth([tuple(p) for p in lane_pts], width=lane_width, line_types=lt))
    return net


def _random_ctrl(seed: int, n: int = 12, radius: float = 70.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    # enforce a minimum angular gap so the track never folds back on itself
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) * 0.6 + angles * 0.4
    r = radius * rng.uniform(0.55, 1.25, n)
    return np.column_stack([r * np.cos(angles), r * np.sin(angles)])


def _valid_layout(center: np.ndarray, half_width: float) -> bool:
    """Corners not tighter than the track is wide, and no two parts of the track overlapping."""
    pts = _resample_closed(center, 2.0)
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    h = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    curvature = np.abs(np.gradient(h)) / 2.0
    if curvature.max() * half_width > 0.75:
        return False
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    n = len(pts)
    idx = np.arange(n)
    sep = np.minimum(np.abs(idx[:, None] - idx[None]), n - np.abs(idx[:, None] - idx[None]))
    far = sep * 2.0 > 6 * half_width          # pairs that are far apart along the track
    return bool(d[far].min() > 2 * half_width + 4.0)


def generate_track_layout(seed: int, difficulty: float) -> tuple[np.ndarray, float]:
    """Procedural closed circuit. difficulty 0 = wide & gentle, 1 = narrow with many tight corners."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    half_width = 6.0 - 1.5 * d
    rng = np.random.default_rng(seed)
    for attempt in range(60):
        soften = 1.0 - min(attempt, 40) / 50        # if layouts keep failing, calm the shape down
        n = 8 + int(round(10 * d * soften))
        jitter = (0.25 + 0.35 * d) * soften
        base = np.linspace(0, 2 * np.pi, n, endpoint=False)
        angles = base + rng.uniform(-0.5, 0.5, n) * (2 * np.pi / n) * jitter
        lo, hi = 1.0 - (0.15 + 0.4 * d) * soften, 1.0 + (0.1 + 0.15 * d) * soften
        r = 80.0 * rng.uniform(lo, hi, n)
        ctrl = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
        center = _catmull_rom_closed(ctrl)
        if _valid_layout(center, half_width):
            # half of the circuits run clockwise, so drivers must learn to turn both ways
            return (center[::-1].copy() if rng.random() < 0.5 else center), half_width
    return _catmull_rom_closed(np.column_stack([80 * np.cos(base), 60 * np.sin(base)])), half_width


CUSTOM_CONTROL_POINTS = {
    "hairpins": np.array([
        [0, 0], [90, 0], [115, 12], [112, 38], [85, 45], [40, 42], [30, 58], [45, 75],
        [100, 78], [125, 95], [110, 118], [-5, 118], [-25, 100], [-22, 60], [-35, 35], [-25, 8],
    ], dtype=float),
    "technical": np.array([
        [0, 0], [60, -5], [85, 15], [75, 40], [95, 60], [130, 55], [150, 80], [130, 110],
        [90, 105], [65, 125], [30, 120], [20, 95], [-10, 90], [-30, 60], [-15, 35], [-30, 15],
    ], dtype=float),
}


# ------------------------------------------------------------------------- registry


def _builtin(env_id: str) -> RoadNetwork:
    env = gym.make(env_id)
    env.reset(seed=0)
    net = env.unwrapped.road.network
    env.close()
    return net


TRACKS = {
    "racetrack": ("highway-env racetrack-v1 · tight technical circuit, 10 m wide",
                  lambda: track_from_network("racetrack", TRACKS["racetrack"][0], _builtin("racetrack-v1"))),
    "oval": ("highway-env racetrack-oval-v1 · simple oval, 15 m wide",
             lambda: track_from_network("oval", TRACKS["oval"][0], _builtin("racetrack-oval-v1"))),
    "large": ("highway-env racetrack-large-v1 · long straights, 15 m wide",
              lambda: track_from_network("large", TRACKS["large"][0], _builtin("racetrack-large-v1"))),
    "hairpins": ("custom · sharp hairpins, 10 m wide", None),
    "technical": ("custom · technical flowing circuit, 10 m wide", None),
    "random": ("custom · procedurally generated, 10 m wide", None),
}
TRACK_NAMES = list(TRACKS)


def parse_spec(spec: str) -> tuple[str, int, float | None]:
    parts = spec.split(":")
    name = parts[0]
    seed = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    difficulty = float(parts[2]) if len(parts) > 2 else None
    return name, seed, difficulty


def make_spec(name: str, seed: int = 0, difficulty: float | None = None) -> str:
    if difficulty is not None:
        return f"{name}:{seed}:{difficulty:.2f}"
    return f"{name}:{seed}" if name == "random" else name


def describe_spec(spec: str) -> str:
    name, seed, difficulty = parse_spec(spec)
    if name == "random" and difficulty is not None:
        return f"random #{seed} (difficulty {difficulty:.2f})"
    return f"random #{seed}" if name == "random" else name


@lru_cache(maxsize=512)
def load_track_spec(spec: str) -> Track:
    """Build a track from a spec string: a track name, "random:SEED", or "random:SEED:DIFFICULTY"."""
    name, seed, difficulty = parse_spec(spec)
    if name == "random" and difficulty is not None:
        center, hw = generate_track_layout(seed, difficulty)
        net = network_from_centerline(center, n_lanes=2, lane_width=hw)
        desc = f"generated · difficulty {difficulty:.2f}, {2 * hw:.0f} m wide"
        track = track_from_network(describe_spec(spec), desc, net)
    else:
        track = load_track(name, seed)
    track.spec = spec if difficulty is not None or name == "random" else name
    return track


@lru_cache(maxsize=32)
def load_track(name: str, seed: int = 0) -> Track:
    if name not in TRACKS:
        raise KeyError(f"unknown track {name!r}; choose from {TRACK_NAMES}")
    desc, builder = TRACKS[name]
    if builder is not None:
        track = builder()
        track.spec = name
        return track
    ctrl = _random_ctrl(seed) if name == "random" else CUSTOM_CONTROL_POINTS[name]
    center = _catmull_rom_closed(ctrl)
    net = network_from_centerline(center, n_lanes=2)
    if name == "random":
        desc = f"{desc} (seed {seed})"
    track = track_from_network(name, desc, net)
    track.spec = make_spec(name, seed)
    return track
