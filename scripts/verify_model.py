"""Checks of the exact bilinear model (Section IX-A of the paper).

  1. sparsity: nonzero counts of M_T (58: 46 x 1/m, 9 x -1/m, 3 x 2/m), M_tau_i (16 each,
     48 for a generic inertia), L_f (40);
  2. the thrust products: over 4000 random rotations the 27 products R_ij R_k3 have rank 22,
     and rank 25 with {1, R_mn} (the 1 + 6 + 15 decomposition);
  3. the reductions of R_ij R_k3 to {1, R, q} fail on reflections (det R = -1): the thrust
     construction uses the cofactor identity of SO(3), not orthogonality alone;
  4. input channels: (M_T T + sum M_tau_i tau_i) Psi equals the true input part of dPsi/dt
     on all 109 rows (relative residual at round-off);
  5. drift: L_f Psi equals dPsi/dt exactly on C1-C5 and C10 (zero remainder rows);
  6. the 40-dim core is closed under L_f, M_T and M_tau_i;
  7. the explicit reductions of the 12 products that are not thrust observables.

    python scripts/verify_model.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from gebkcd import model as gm                   # noqa: E402
from gebkcd.so3 import random_rotation           # noqa: E402

m, J, g = gm.SIM_MASS, gm.SIM_INERTIA, gm.GRAVITY


def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def main():
    allok = True
    mdl = gm.build_model(m, J, g)
    Lf, MT, Mt = mdl.Lf, mdl.MT, mdl.Mt

    print('1. sparsity (m = %.2f kg, J = diag(%s))' % (m, ', '.join(f'{x:g}' for x in np.diag(J))))
    nT = np.count_nonzero(MT)
    npos, nneg, ntwo = (np.sum(np.isclose(MT, 1/m)), np.sum(np.isclose(MT, -1/m)), np.sum(np.isclose(MT, 2/m)))
    print(f'     M_T: {nT} nonzeros ({npos} x 1/m, {nneg} x -1/m, {ntwo} x 2/m)')
    allok &= check('M_T has 58 nonzeros: 46 x 1/m, 9 x -1/m, 3 x 2/m', (nT, npos, nneg, ntwo) == (58, 46, 9, 3))
    nt = [int(np.count_nonzero(M)) for M in Mt]
    print(f'     M_tau: {nt} nonzeros (diagonal J)')
    allok &= check('each M_tau_i has 16 nonzeros (diagonal J)', nt == [16, 16, 16])
    Jg = J + np.array([[0, 2e-3, 1e-3], [2e-3, 0, 3e-3], [1e-3, 3e-3, 0]])
    ntg = [int(np.count_nonzero(M)) for M in gm.build_model(m, Jg, g).Mt]
    allok &= check(f'each M_tau_i has 48 nonzeros for a generic J (got {ntg})', ntg == [48, 48, 48])
    allok &= check(f'L_f has 40 nonzeros (got {np.count_nonzero(Lf)})', np.count_nonzero(Lf) == 40)

    print('2. thrust products over 4000 random rotations')
    rng = np.random.default_rng(0)
    Rs = [random_rotation(rng) for _ in range(4000)]
    S = np.array([[R[i, j]*R[k, 2] for i in range(3) for j in range(3) for k in range(3)] for R in Rs])
    one = np.array([[1] + list(R.ravel()) for R in Rs])
    rk = lambda A: np.linalg.matrix_rank(A, tol=1e-8)   # noqa: E731
    r1, r2 = rk(S), rk(np.hstack([S, one]))
    allok &= check(f'rank of the 27 products = {r1} (22), with {{1, R_mn}} = {r2} (25)', (r1, r2) == (22, 25))
    qf = lambda R: [R[a-1, b-1]*R[c-1, 2] for a, b, c in gm.Q]   # noqa: E731
    B = np.hstack([one, np.array([qf(R) for R in Rs])])
    allok &= check(f'{{1, R, q}} has rank 25 (got {rk(B)})', rk(B) == 25)

    print('3. reflections')
    C, *_ = np.linalg.lstsq(B, S, rcond=None)
    C[np.abs(C) < 1e-9] = 0
    fit = np.abs(B @ C - S).max()
    Sm = np.array([[(-R)[i, j]*(-R)[k, 2] for i in range(3) for j in range(3) for k in range(3)] for R in Rs[:200]])
    Bm = np.hstack([np.array([[1] + list((-R).ravel()) for R in Rs[:200]]), np.array([qf(-R) for R in Rs[:200]])])
    err = np.abs(Bm @ C - Sm).max()
    print(f'     reduction error on SO(3): {fit:.1e};  on det R = -1: {err:.2f}')
    allok &= check('reductions exact on SO(3) and fail on reflections', fit < 1e-10 and err > 0.1)

    print('4./5. identity dPsi/dt = (L_f + T M_T + sum tau_i M_tau_i) Psi + e_f  (500 random states)')
    # Every observable is at most quadratic in the state, so along a straight line x + h dx it is
    # a quadratic in h and the central difference is exact; h = 1e-2 keeps round-off small.
    H = 1e-2
    rng = np.random.default_rng(5)
    rT = rtau = rphys = 0.0
    for _ in range(500):
        R = random_rotation(rng)
        p, w, v = rng.normal(size=3), rng.normal(size=3)*2, rng.normal(size=3)*2
        T, tau = rng.uniform(5, 20), rng.normal(size=3)*0.1
        P = gm.Psi(R, p, w, v)
        drift = gm.dPsi_dt(mdl, R, p, w, v, 0, np.zeros(3), h=H)
        dT = gm.dPsi_dt(mdl, R, p, w, v, T, np.zeros(3), h=H) - drift
        dtau = gm.dPsi_dt(mdl, R, p, w, v, 0, tau, h=H) - drift
        rT = max(rT, np.abs(dT - T*MT @ P).max()/np.abs(dT).max())
        rtau = max(rtau, np.abs(dtau - sum(Mt[i]*tau[i] for i in range(3)) @ P).max()/np.abs(dtau).max())
        full = gm.dPsi_dt(mdl, R, p, w, v, T, tau, h=H)
        A = Lf + MT*T + sum(Mt[i]*tau[i] for i in range(3))
        rphys = max(rphys, np.abs((full - A @ P)[gm.REMAINDER_FREE_ROWS]).max())
    print(f'     thrust channel relative residual {rT:.1e}, torque channels {rtau:.1e}')
    allok &= check('input channels exact on all 109 rows (round-off)', rT < 1e-11 and rtau < 1e-11)
    print(f'     max residual on C1-C5 and C10: {rphys:.1e}')
    allok &= check('drift remainder zero on C1-C5 and C10', rphys < 1e-10)

    print('6. 40-dim core')
    core = gm.CORE
    rest = [i for i in range(gm.N) if i not in core]
    closed = all(np.count_nonzero(M[np.ix_(core, rest)]) == 0 for M in [Lf, MT] + Mt)
    allok &= check(f'core of size {len(core)} closed under L_f, M_T, M_tau_i', closed and len(core) == 40)

    print('7. reductions of the products R_ij R_k3 that are not thrust observables')
    for name, terms in mdl.reductions:
        print('     %-9s = ' % name + ' '.join(('%+d ' % c if abs(c) != 1 else ('+ ' if c > 0 else '- ')) + t
                                              for t, c in terms))

    print('\nALL CHECKS PASSED' if allok else '\nSOME CHECKS FAILED')
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
