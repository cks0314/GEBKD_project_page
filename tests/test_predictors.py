"""Analytic sensitivities of the NMPC and BMPC predictors against finite differences."""
import numpy as np
from scipy.linalg import expm

from gebkcd.closed_loop import default_config
from gebkcd.mpc import make_predictor
from gebkcd.rigid_body import RigidBody, pack, unpack
from gebkcd.so3 import hat

CFG = default_config()


def _fd(step, x, u, eps=1e-6):
    xn = step(x, u)
    A = np.zeros((len(xn), len(x)))
    B = np.zeros((len(xn), len(u)))
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = eps
        A[:, i] = (step(x+d, u) - step(x-d, u))/(2*eps)
    for i in range(len(u)):
        d = np.zeros(len(u))
        d[i] = eps
        B[:, i] = (step(x, u+d) - step(x, u-d))/(2*eps)
    return A, B


def _state(rng):
    return (expm(hat(0.4*rng.standard_normal(3))), rng.standard_normal(3), 0.5*rng.standard_normal(3),
            rng.standard_normal(3))


def test_rigid_body_rk4_sensitivities():
    rb = RigidBody(CFG.m, CFG.J, CFG.g)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = pack(*_state(rng))
        u = np.array([CFG.m*CFG.g + 2*rng.standard_normal(), *(0.1*rng.standard_normal(3))])
        _, Ad, Bd = rb.rk4_sens(x, u, CFG.dt)
        Af, Bf = _fd(lambda x, u: rb.rk4_sens(x, u, CFG.dt)[0], x, u)
        assert np.abs(Ad - Af).max() < 1e-7
        assert np.abs(Bd - Bf).max() < 1e-7


def test_bilinear_rk4_sensitivities():
    pred = make_predictor('bmpc', CFG)
    rng = np.random.default_rng(1)
    for _ in range(5):
        z = pred.lift(_state(rng))
        u = np.array([CFG.m*CFG.g + 2*rng.standard_normal(), *(0.1*rng.standard_normal(3))])
        _, Ad, Bd = pred.step(z, u)
        Af, Bf = _fd(lambda z, u: pred.step(z, u)[0], z, u)
        assert np.abs(Ad - Af).max() < 1e-7
        assert np.abs(Bd - Bf).max() < 1e-7


def test_outputs_agree_between_predictors():
    """Both linear output maps pick the same physical quantities."""
    rng = np.random.default_rng(2)
    bm = make_predictor('bmpc', CFG)
    nm = make_predictor('nmpc', CFG)
    for _ in range(5):
        s = _state(rng)
        assert np.allclose(bm.output(bm.lift(s))[0], nm.output(nm.lift(s))[0])


def test_bilinear_one_step_matches_plant_at_zero_rate():
    """With w = 0 and zero torque the remainder vanishes, so the core prediction is exact up to RK4."""
    bm = make_predictor('bmpc', CFG)
    rb = RigidBody(CFG.m, CFG.J, CFG.g)
    R = expm(hat([0.3, -0.2, 0.1]))
    s = (R, np.array([0, 0, 1.]), np.zeros(3), np.array([1., 0, 0]))
    u = np.array([CFG.m*CFG.g*1.1, 0, 0, 0])
    z, _, _ = bm.step(bm.lift(s), u)
    Rn, pn, wn, vn = rb.plant_step(*s, u, CFG.dt)
    assert np.abs(z[10:13] - pn).max() < 1e-9
    xn = rb.rk4_sens(pack(*s), u, CFG.dt)[0]
    assert np.abs(unpack(xn)[1] - pn).max() < 1e-9
