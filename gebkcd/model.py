"""The generator-exact bilinear Koopman model of the quadrotor on SE(3).

State x = (R, p, w, v): attitude R in SO(3) (body to world), world position p, body rate w,
world velocity v, with

    dR/dt = R [w]_x,   dp/dt = v,   J dw/dt = tau - w x J w,   m dv/dt = T R e3 - m g e3.

Dictionary Psi(x) in R^109 (Section III of the paper), in this order:

    C1   1                          1
    C2   R_ij                       9
    C3   p_k                        3
    C4   w_l                        3
    C5   v_l                        3
    C6   R_ij w_k                  27
    C7   R_ij v_k                  27
    C8   w_a w_b   (a <= b)         6
    C9   w_a v_b                    9
    C10  v_a v_b   (a <= b)         6
    Cq   q_abc = R_ab R_c3         15   (the spin-two thrust observables)

Exact identity (Theorem 9):

    dPsi/dt = (L_f + M_T T + sum_i M_tau_i tau_i) Psi + e_f(x),

where M_T and M_tau_i are constant and exact at every attitude, and the drift remainder e_f
is zero on C1-C5 and C10. The controller predicts with this equation and drops e_f.

`build_model(m, J, g)` returns every matrix and index map. All matrices are built in closed
form from (m, J, g); nothing is fitted to data. The one numerical step, expressing the 27
products R_ij R_k3 in the basis {1, R_mn, q_abc}, finds integer coefficients by least
squares over random rotations and rounds them; `build_model` checks that the rounded
expansion is exact.
"""
import itertools
from types import SimpleNamespace

import numpy as np

from .so3 import hat, random_rotation

# The 15 spin-two observables q_abc = R_ab R_c3 (1-based indices, as in the paper).
Q = [(1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 2, 1), (1, 2, 2), (1, 2, 3), (1, 3, 1), (1, 3, 2),
     (1, 3, 3), (2, 1, 2), (2, 1, 3), (2, 2, 2), (2, 2, 3), (2, 3, 2), (2, 3, 3)]
SYM = [(a, b) for a in range(3) for b in range(a, 3)]   # index pairs a <= b

# ---------------------------------------------------------------- dictionary index map
IDX = {}


def _add(key):
    IDX[key] = len(IDX)


_add(('1',))
for _i in range(3):
    for _j in range(3):
        _add(('R', _i, _j))
for _k in range(3):
    _add(('p', _k))
for _k in range(3):
    _add(('w', _k))
for _k in range(3):
    _add(('v', _k))
for _i in range(3):
    for _j in range(3):
        for _k in range(3):
            _add(('Rw', _i, _j, _k))
for _i in range(3):
    for _j in range(3):
        for _k in range(3):
            _add(('Rv', _i, _j, _k))
for _a, _b in SYM:
    _add(('ww', _a, _b))
for _a in range(3):
    for _b in range(3):
        _add(('wv', _a, _b))
for _a, _b in SYM:
    _add(('vv', _a, _b))
for _s in range(len(Q)):
    _add(('q', _s))
N = len(IDX)
assert N == 109

# First row of each class in Psi, and its name (used by figures and tests).
CLASS_STARTS = [0, 1, 10, 13, 16, 19, 46, 73, 79, 88, 94, 109]
CLASS_NAMES = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'Cq']

# Rows on which the drift remainder vanishes identically: C1-C5 and C10.
REMAINDER_FREE_ROWS = [0] + [IDX[k] for k in IDX if k[0] in ('R', 'p', 'w', 'v', 'vv')]

# 40-dim predictive core (Proposition 18, diagonal J): physical rows, R_is w_l (s != l),
# w_a w_b (a < b). Closed under L_f, M_T and M_tau for every input.
CORE = ([0] + [IDX[k] for k in IDX if k[0] in ('R', 'p', 'w', 'v')]
        + [IDX[('Rw', i, s, l)] for i in range(3) for s in range(3) for l in range(3) if s != l]
        + [IDX[('ww', a, b)] for a, b in SYM if a != b])


def Psi(R, p, w, v):
    """The 109 observables at state (R, p, w, v)."""
    out = np.zeros(N)
    out[0] = 1
    for k, i in IDX.items():
        t = k[0]
        if t == 'R':
            out[i] = R[k[1], k[2]]
        elif t == 'p':
            out[i] = p[k[1]]
        elif t == 'w':
            out[i] = w[k[1]]
        elif t == 'v':
            out[i] = v[k[1]]
        elif t == 'Rw':
            out[i] = R[k[1], k[2]]*w[k[3]]
        elif t == 'Rv':
            out[i] = R[k[1], k[2]]*v[k[3]]
        elif t == 'ww':
            out[i] = w[k[1]]*w[k[2]]
        elif t == 'wv':
            out[i] = w[k[1]]*v[k[2]]
        elif t == 'vv':
            out[i] = v[k[1]]*v[k[2]]
        elif t == 'q':
            a, b, c = Q[k[1]]
            out[i] = R[a-1, b-1]*R[c-1, 2]
    return out


def build_model(m, J, g=9.81, seed=1):
    """Build L_f, M_T and M_tau_i for mass m, inertia J (3x3) and gravity g.

    Returns a SimpleNamespace with fields m, J, Ji, g, Lf, MT, Mt (list of three
    M_tau_i), and `reductions`: the expansion of every R_ij R_k3 that is not itself a
    thrust observable, as a list of (name, [(basis element, integer coefficient), ...]).
    """
    J = np.asarray(J, float)
    Ji = np.linalg.inv(J)
    eps = np.zeros((3, 3, 3))
    for a, b, c in itertools.permutations(range(3)):
        eps[a, b, c] = np.linalg.det(np.eye(3)[[a, b, c]])

    # ---------------- drift: L_f (Table II, "kept" column)
    Lf = np.zeros((N, N))
    for i in range(3):                      # C2: dR_ij/dt = sum_s R_is hat(w)_sj  -> C6
        for j in range(3):
            for s in range(3):
                for l in range(3):
                    c = hat(np.eye(3)[l])[s, j]
                    if c != 0:
                        Lf[IDX[('R', i, j)], IDX[('Rw', i, s, l)]] += c
    for k in range(3):                      # C3: dp/dt = v  -> C5
        Lf[IDX[('p', k)], IDX[('v', k)]] = 1
    for l in range(3):                      # C4: Euler, dw/dt = -J^-1 (w x J w)  -> C8
        for a in range(3):
            for b in range(3):
                c = -sum(Ji[l, r]*eps[r, a, d]*J[d, b] for r in range(3) for d in range(3))
                if abs(c) > 1e-14:
                    key = ('ww', min(a, b), max(a, b))
                    Lf[IDX[('w', l)], IDX[key]] += c
    Lf[np.abs(Lf) < 1e-14] = 0
    Lf[IDX[('v', 2)], 0] = -g               # C5: gravity  -> C1
    for i in range(3):                      # C7: -g delta_k3 R_ij  -> C2
        for j in range(3):
            Lf[IDX[('Rv', i, j, 2)], IDX[('R', i, j)]] = -g
    for a in range(3):                      # C9: -g delta_b3 w_a  -> C4
        Lf[IDX[('wv', a, 2)], IDX[('w', a)]] = -g
    for a, b in SYM:                        # C10: -g (delta_a3 v_b + delta_b3 v_a)  -> C5
        if b == 2:
            Lf[IDX[('vv', a, b)], IDX[('v', a)]] += -g
        if a == 2:
            Lf[IDX[('vv', a, b)], IDX[('v', b)]] += -g

    # ---------------- thrust: M_T  (L_bT = (1/m) sum_k R_k3 d/dv_k)
    rng = np.random.default_rng(seed)
    Rs = [random_rotation(rng) for _ in range(600)]
    B = np.array([[1] + list(R.ravel()) + [R[a-1, b-1]*R[c-1, 2] for a, b, c in Q] for R in Rs])
    cols = [0] + [IDX[('R', i, j)] for i in range(3) for j in range(3)] + [IDX[('q', s)] for s in range(15)]
    basis_names = ['1'] + [f'R{i+1}{j+1}' for i in range(3) for j in range(3)] + ['q(%d,%d,%d)' % t for t in Q]
    MT = np.zeros((N, N))
    for l in range(3):                      # C5: v_l -> R_l3 / m
        MT[IDX[('v', l)], IDX[('R', l, 2)]] = 1/m
    reductions = []
    for i in range(3):                      # C7: R_ij v_k -> R_ij R_k3 / m, expanded in {1, R, q}
        for j in range(3):
            for k in range(3):
                y = np.array([R[i, j]*R[k, 2] for R in Rs])
                c, *_ = np.linalg.lstsq(B, y, rcond=None)
                c[np.abs(c) < 1e-9] = 0
                cr = np.round(c)
                assert np.abs(B @ cr - y).max() < 1e-9, 'reduction of R_ij R_k3 is not exact'
                MT[IDX[('Rv', i, j, k)], cols] = cr/m
                if (i+1, j+1, k+1) not in Q:
                    reductions.append((f'R{i+1}{j+1}R{k+1}3',
                                       [(basis_names[t], int(cr[t])) for t in np.nonzero(cr)[0]]))
    for a in range(3):                      # C9: w_a v_b -> w_a R_b3 / m   (C6)
        for b in range(3):
            MT[IDX[('wv', a, b)], IDX[('Rw', b, 2, a)]] = 1/m
    for a, b in SYM:                        # C10: v_a v_b -> (v_a R_b3 + v_b R_a3) / m   (C7)
        MT[IDX[('vv', a, b)], IDX[('Rv', a, 2, b)]] += 1/m
        MT[IDX[('vv', a, b)], IDX[('Rv', b, 2, a)]] += 1/m

    # ---------------- torques: M_tau_i  (L_btau_i = sum_l (J^-1)_li d/dw_l)
    Mt = [np.zeros((N, N)) for _ in range(3)]
    for i in range(3):
        for l in range(3):                  # C4 -> C1
            Mt[i][IDX[('w', l)], 0] = Ji[l, i]
        for a in range(3):                  # C6 -> C2
            for b in range(3):
                for l in range(3):
                    Mt[i][IDX[('Rw', a, b, l)], IDX[('R', a, b)]] = Ji[l, i]
        for a, b in SYM:                    # C8 -> C4
            Mt[i][IDX[('ww', a, b)], IDX[('w', b)]] += Ji[a, i]
            Mt[i][IDX[('ww', a, b)], IDX[('w', a)]] += Ji[b, i]
        for a in range(3):                  # C9 -> C5
            for b in range(3):
                Mt[i][IDX[('wv', a, b)], IDX[('v', b)]] = Ji[a, i]

    return SimpleNamespace(m=m, J=J, Ji=Ji, g=g, Lf=Lf, MT=MT, Mt=Mt, reductions=reductions)


def flow(model, R, p, w, v, T, tau):
    """Rigid-body vector field (dR, dp, dw, dv) for thrust T and body torque tau."""
    J, Ji, m, g = model.J, model.Ji, model.m, model.g
    return R @ hat(w), v, Ji @ (tau - np.cross(w, J @ w)), np.array([0, 0, -g]) + R[:, 2]*T/m


def dPsi_dt(model, R, p, w, v, T, tau, h=1e-6):
    """True time derivative of Psi along the rigid-body flow (central difference)."""
    dR, dp, dw, dv = flow(model, R, p, w, v, T, tau)
    return (Psi(R+h*dR, p+h*dp, w+h*dw, v+h*dv) - Psi(R-h*dR, p-h*dp, w-h*dw, v-h*dv))/(2*h)


# Airframe used in all simulations of the paper (Section IX).
SIM_MASS = 1.3
SIM_INERTIA = np.diag([.02, .03, .04])
GRAVITY = 9.81
