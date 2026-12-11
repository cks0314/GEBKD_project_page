"""Exactness and structure of the bilinear model (Theorems 3, 7, 9; Propositions 12, 18)."""
import numpy as np
import pytest

from gebkcd import model as gm
from gebkcd.so3 import random_rotation

MDL = gm.build_model(gm.SIM_MASS, gm.SIM_INERTIA, gm.GRAVITY)
H = 1e-2   # observables are quadratic along x + h dx, so the central difference is exact


def _states(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield (random_rotation(rng), rng.normal(size=3), 2*rng.normal(size=3), 2*rng.normal(size=3),
               rng.uniform(5, 20), 0.1*rng.normal(size=3))


def test_dictionary_size_and_classes():
    assert gm.N == 109
    sizes = np.diff(gm.CLASS_STARTS)
    assert list(sizes) == [1, 9, 3, 3, 3, 27, 27, 6, 9, 6, 15]
    assert len(gm.CORE) == 40


def test_sparsity_counts():
    m = gm.SIM_MASS
    MT = MDL.MT
    assert np.count_nonzero(MT) == 58
    assert np.sum(np.isclose(MT, 1/m)) == 46
    assert np.sum(np.isclose(MT, -1/m)) == 9
    assert np.sum(np.isclose(MT, 2/m)) == 3
    assert [np.count_nonzero(M) for M in MDL.Mt] == [16, 16, 16]
    assert np.count_nonzero(MDL.Lf) == 40


def test_generic_inertia_torque_sparsity():
    J = gm.SIM_INERTIA + np.array([[0, 2e-3, 1e-3], [2e-3, 0, 3e-3], [1e-3, 3e-3, 0]])
    assert [np.count_nonzero(M) for M in gm.build_model(1.0, J).Mt] == [48, 48, 48]


def test_thrust_matrix_entries_are_multiples_of_inverse_mass():
    for m in (0.484, 1.3, 2.7):
        MT = gm.build_model(m, gm.SIM_INERTIA).MT
        vals = MT[MT != 0]*m
        assert np.allclose(vals, np.round(vals))


@pytest.mark.parametrize('channel', ['thrust', 'torque'])
def test_input_channels_exact_on_all_rows(channel):
    for R, p, w, v, T, tau in _states(100):
        P = gm.Psi(R, p, w, v)
        drift = gm.dPsi_dt(MDL, R, p, w, v, 0, np.zeros(3), h=H)
        if channel == 'thrust':
            d = gm.dPsi_dt(MDL, R, p, w, v, T, np.zeros(3), h=H) - drift
            pred = T*MDL.MT @ P
        else:
            d = gm.dPsi_dt(MDL, R, p, w, v, 0, tau, h=H) - drift
            pred = sum(tau[i]*MDL.Mt[i] for i in range(3)) @ P
        assert np.abs(d - pred).max() <= 1e-11*np.abs(d).max()


def test_drift_remainder_confined():
    """e_f = 0 on C1-C5 and C10; e_f = 0 whenever w = 0."""
    for R, p, w, v, T, tau in _states(100, seed=1):
        P = gm.Psi(R, p, w, v)
        A = MDL.Lf + T*MDL.MT + sum(tau[i]*MDL.Mt[i] for i in range(3))
        ef = gm.dPsi_dt(MDL, R, p, w, v, T, tau, h=H) - A @ P
        assert np.abs(ef[gm.REMAINDER_FREE_ROWS]).max() < 1e-10
        w0 = np.zeros(3)
        ef0 = gm.dPsi_dt(MDL, R, p, w0, v, T, tau, h=H) - A @ gm.Psi(R, p, w0, v)
        assert np.abs(ef0).max() < 1e-10


def test_core_closed():
    core = gm.CORE
    rest = [i for i in range(gm.N) if i not in core]
    for M in [MDL.Lf, MDL.MT] + MDL.Mt:
        assert np.count_nonzero(M[np.ix_(core, rest)]) == 0


def test_thrust_product_ranks():
    rng = np.random.default_rng(0)
    Rs = [random_rotation(rng) for _ in range(2000)]
    S = np.array([[R[i, j]*R[k, 2] for i in range(3) for j in range(3) for k in range(3)] for R in Rs])
    one = np.array([[1] + list(R.ravel()) for R in Rs])
    assert np.linalg.matrix_rank(S, tol=1e-8) == 22
    assert np.linalg.matrix_rank(np.hstack([S, one]), tol=1e-8) == 25


def test_reductions_fail_on_reflections():
    rng = np.random.default_rng(3)
    R = -random_rotation(rng)          # det R = -1
    P = gm.Psi(R, np.zeros(3), np.zeros(3), np.zeros(3))
    m = gm.SIM_MASS
    worst = 0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                row = MDL.MT[gm.IDX[('Rv', i, j, k)]]
                worst = max(worst, abs(m*row @ P - R[i, j]*R[k, 2]))
    assert worst > 0.1


def test_class_block_pattern_matches_figure_2():
    """Class-to-class blocks of M_tau, M_T and L_f, as drawn in figures/fig_model_hero (gen.py)."""
    cs = gm.CLASS_STARTS

    def blocks(M):
        return {(i+1, j+1) for i in range(11) for j in range(11) if np.any(M[cs[i]:cs[i+1], cs[j]:cs[j+1]])}
    assert blocks(sum(np.abs(M) for M in MDL.Mt)) == {(4, 1), (6, 2), (8, 4), (9, 5)}
    assert blocks(MDL.MT) == {(5, 2), (9, 6), (10, 7), (7, 1), (7, 2), (7, 11)}
    assert blocks(MDL.Lf) == {(2, 6), (3, 5), (4, 8), (5, 1), (7, 2), (9, 4), (10, 5)}
