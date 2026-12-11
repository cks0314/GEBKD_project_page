"""Short closed-loop runs: all controllers track the butterfly; archived runs are reproduced."""
import os
import pickle

import numpy as np
import pytest

from gebkcd.closed_loop import simulate
from gebkcd.references import slug

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'runs')


@pytest.mark.parametrize('kind', ['bmpc', 'nmpc', 'kq'])
def test_short_run_tracks(kind):
    if kind == 'kq':
        pytest.importorskip('kq_lmpc_quadrotor')
    o = simulate(kind, 'Butterfly', duration=1.0)
    assert not o['div']
    assert o['er'].max() < 0.02


@pytest.mark.parametrize('kind', ['bmpc', 'nmpc', 'kq'])
@pytest.mark.parametrize('path', ['Butterfly', 'Octahedron'])
def test_reproduces_archived_runs(path, kind):
    """The first 0.4 s match the archived results (results/runs) bit for bit."""
    f = os.path.join(RUNS, f'{slug(path)}_{kind}.pkl')
    if not os.path.exists(f):
        pytest.skip('archived run not present')
    if kind == 'kq':
        pytest.importorskip('kq_lmpc_quadrotor')
    with open(f, 'rb') as fh:
        ref = pickle.load(fh)
    o = simulate(kind, path, duration=0.4)
    n = len(o['tr'])
    assert np.array_equal(o['tr'], ref['tr'][:n])
