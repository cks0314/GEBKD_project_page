"""The six references reach the peak speed and body rate listed in Table IV."""
import numpy as np
import pytest

from gebkcd.references import PATHS, envelope, ref_fn

TABLE_IV = {  # v (m/s), |w| (rad/s)
    'Butterfly': (1.6, 0.3), 'Random Spline': (3.1, 2.5), 'Satellite Orbit': (4.0, 3.5),
    'Aggressive 3D (I)': (4.5, 4.0), 'Aggressive 3D (II)': (4.5, 4.0), 'Octahedron': (3.0, 5.0),
}


@pytest.mark.parametrize('name', list(PATHS))
def test_envelope(name):
    e = envelope(name)
    v, w = TABLE_IV[name]
    assert round(e['v'], 1) == v
    assert round(e['w'], 1) == w


@pytest.mark.parametrize('name', list(PATHS))
def test_closed_and_smooth(name):
    r, T = ref_fn(name)
    p0, v0, a0 = r(0.0)
    p1, v1, a1 = r(T)
    assert np.allclose(p0, p1, atol=1e-9)
    assert np.allclose(v0, v1, atol=1e-4)
    assert np.isfinite(a0).all()
