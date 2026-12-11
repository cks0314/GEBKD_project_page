"""KQ-LMPC baseline: numpy implementation (used for timing) against the authors' code."""
import numpy as np
import pytest
from scipy.linalg import expm

pytest.importorskip('kq_lmpc_quadrotor')

from gebkcd.closed_loop import default_config        # noqa: E402
from gebkcd.kq_lmpc import state18                    # noqa: E402
from gebkcd.mpc import make_predictor                 # noqa: E402
from gebkcd.so3 import hat                            # noqa: E402

CFG = default_config()


def test_fast_matches_authors_code():
    ref = make_predictor('kq', CFG, fast_kq=False)
    fast = make_predictor('kq', CFG, fast_kq=True)
    rng = np.random.default_rng(1)
    for _ in range(50):
        R = expm(hat(rng.normal(size=3)))
        p, w, v = rng.normal(size=3), 2*rng.normal(size=3), rng.normal(size=3)
        X = ref.lift((R, p, w, v))
        assert np.abs(fast.lift((R, p, w, v)) - X).max() < 1e-12
        assert np.abs(fast.calB_np(R, p, w, v) - ref.kq.fcn_calB(state18(R, p, w, v))).max() < 1e-10
        y, D = fast.output(X)
        assert np.abs(y - ref.y(X)).max() < 1e-12
        assert np.abs(D - ref.dy_numeric(X)).max() < 1e-7


def test_lift_dimension():
    assert make_predictor('kq', CFG).n == 45
