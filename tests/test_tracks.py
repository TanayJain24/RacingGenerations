import numpy as np
import pytest

from simulation.tracks import TRACK_NAMES, load_track


@pytest.fixture(scope="module", params=TRACK_NAMES)
def track(request):
    return load_track(request.param)


def test_track_basics(track):
    assert track.n >= 100
    assert track.half_width > 0
    assert track.center.shape == (track.n, 2)
    assert np.all(np.isfinite(track.center))
    assert track.length == pytest.approx(track.n * track.spacing)


def test_track_is_closed(track):
    steps = np.linalg.norm(np.diff(track.center, axis=0), axis=1)
    gap = np.linalg.norm(track.center[0] - track.center[-1])
    assert gap == pytest.approx(track.spacing, rel=0.05)
    # uniformly sampled everywhere, no jumps
    assert steps.max() < 1.5 * track.spacing
    assert steps.min() > 0.5 * track.spacing


def test_unit_tangents_and_normals(track):
    np.testing.assert_allclose(np.linalg.norm(track.tangent, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(track.normal, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(track.tangent * track.normal, axis=1), 0.0, atol=1e-9)
    # normal points left: tangent x normal = +1
    cross = track.tangent[:, 0] * track.normal[:, 1] - track.tangent[:, 1] * track.normal[:, 0]
    np.testing.assert_allclose(cross, 1.0, atol=1e-9)


def test_start_pose_on_centre_line(track):
    pos, heading = track.start_pose()
    d = np.linalg.norm(track.center - pos, axis=1)
    assert d.min() < 1e-9
    i = int(np.argmin(d))
    assert np.angle(np.exp(1j * (heading - track.heading[i]))) == pytest.approx(0.0, abs=1e-9)


def test_edges_offset_by_half_width(track):
    np.testing.assert_allclose(np.linalg.norm(track.left - track.right, axis=1), 2 * track.half_width)


def test_random_track_depends_on_seed():
    a, b = load_track("random", 1), load_track("random", 2)
    assert a.n != b.n or not np.allclose(a.center, b.center)


def test_unknown_track():
    with pytest.raises(KeyError):
        load_track("nope")
