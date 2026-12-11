"""Model along a plan (Proposition 17, Table III).

Lifting in the error coordinates of a planned manoeuvre,

    R_e = R_r^T R,   w_e = w - w_r,

gives a 52-dim core (C1-C5, all of C6, all of C8) whose drift, after removing the same
C6/C8 remainder blocks as the state-based model, is LINEAR in the core with coefficients
that depend only on the plan (R_r, w_r, dw_r/dt) and the inputs (T, tau).

The script
  1. checks this closure numerically for random plans (least-squares fit, relative residual),
  2. reproduces Table III: attitude prediction error of the plain 40-dim core and of the
     52-dim model along the plan, for a roll at constant planned rate and a deviation
     |w_e| = 1.2 rad/s (median over 20 random directions, hover thrust, zero torque).

Vehicle: the hardware quadrotor of Section X (m = 0.4838 kg, J = diag(0.922, 1.212, 1.113) g m^2).

    python scripts/refframe_check.py
"""
import os
import sys

import numpy as np
from scipy.linalg import expm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from gebkcd import model as gm                 # noqa: E402
from gebkcd.so3 import hat, rot_from_quat      # noqa: E402

J = np.diag([9.22e-4, 1.212e-3, 1.113e-3])
Ji = np.linalg.inv(J)
m = 0.4838
g = 9.81
e3 = np.array([0, 0, 1.])
SYM = gm.SYM


def core52(Re, p, we, v):
    return np.concatenate([[1], Re.ravel(), p, we, v,
                           [Re[i, j]*we[k] for i in range(3) for j in range(3) for k in range(3)],
                           [we[a]*we[b] for a, b in SYM]])


def flow_rf(Re, p, we, v, plan):
    """Dynamics in the error coordinates of plan = (R_r, w_r, dw_r/dt, T, tau)."""
    Rr, wr, wrd, T, tau = plan
    c = -Ji @ np.cross(wr, J @ wr) - wrd
    dRe = Re @ hat(we) + Re @ hat(wr) - hat(wr) @ Re
    dwe = Ji @ (tau - np.cross(we, J @ we) - np.cross(we, J @ wr) - np.cross(wr, J @ we)) + c
    dv = T/m*Rr @ Re @ e3 - g*e3
    return dRe, v, dwe, dv


def dcore52(Re, p, we, v, plan, h=1e-6):
    d = flow_rf(Re, p, we, v, plan)
    return (core52(Re+h*d[0], p+h*d[1], we+h*d[2], v+h*d[3])
            - core52(Re-h*d[0], p-h*d[1], we-h*d[2], v-h*d[3]))/(2*h)


def remainder52(Re, we):
    """The C6 and C8 remainder blocks evaluated at (R_e, w_e)."""
    f = -Ji @ np.cross(we, J @ we)
    dR = Re @ hat(we)
    e = np.zeros(52)
    e[19:46] = [dR[i, j]*we[k] + Re[i, j]*f[k] for i in range(3) for j in range(3) for k in range(3)]
    e[46:52] = [f[a]*we[b] + we[a]*f[b] for a, b in SYM]
    return e


def fit_generator(plan, rng, n=300):
    """Least-squares generator A(plan) of the 52-dim model: d core/dt - remainder = A core."""
    X = []
    Y = []
    for _ in range(n):
        Re = rot_from_quat(rng.normal(size=4))
        p = rng.normal(size=3)
        we = rng.normal(size=3)*2
        v = rng.normal(size=3)
        X.append(core52(Re, p, we, v))
        Y.append(dcore52(Re, p, we, v, plan) - remainder52(Re, we))
    X = np.array(X)
    Y = np.array(Y)
    A, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return A, X, Y


def rk4(A, z, dt, n):
    for _ in range(n):
        k1 = A @ z
        k2 = A @ (z+dt/2*k1)
        k3 = A @ (z+dt/2*k2)
        k4 = A @ (z+dt*k3)
        z = z + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    return z


def true_R(R0, w0, t, h=1e-4):
    """Torque-free attitude (Lie-group Euler, fine step)."""
    R = R0.copy()
    w = w0.copy()
    for _ in range(int(round(t/h))):
        k1 = Ji @ (-np.cross(w, J @ w))
        R = R @ expm(h*hat(w))
        w = w + h*k1
    return R


def proj(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1)/2, -1, 1)))


def main():
    # 1. closure
    rng = np.random.default_rng(3)
    worst = 0
    for _ in range(6):
        plan = (rot_from_quat(rng.normal(size=4)), rng.normal(size=3)*15, rng.normal(size=3)*50,
                rng.uniform(1, 10), rng.normal(size=3)*0.05)
        A, X, Y = fit_generator(plan, rng, n=400)
        worst = max(worst, np.abs(X @ A - Y).max()/np.abs(Y).max())
    print(f'1. closure of the 52-dim model along a plan: relative residual {worst:.1e} (worst of 6 random plans)')

    # 2. Table III
    mdl = gm.build_model(m, J, g)
    core = gm.CORE
    Ac = (mdl.Lf + mdl.MT*(m*g))[np.ix_(core, core)]
    # random stream used for Table III in the paper
    rng = np.random.default_rng(1)
    rng.normal(size=(600, 4))
    dt = 0.01
    horizons = (0.1, 0.2, 0.4)
    print('\n2. Table III: attitude prediction error (deg), roll at constant planned rate, |w_e| = 1.2 rad/s,')
    print('   median of 20 random deviation directions')
    print('   plan rate | plain 40-dim core       | along the plan (52-dim)')
    print('   (rad/s)   | 0.1 s   0.2 s   0.4 s   | 0.1 s   0.2 s   0.4 s')
    for Om in (3, 6, 12, 18, 24):
        wr = np.array([Om, 0, 0.])
        A, _, _ = fit_generator((np.eye(3), wr, np.zeros(3), m*g, np.zeros(3)), rng)
        A[np.abs(A) < 1e-8] = 0
        Aref = A.T
        res_p = []
        res_r = []
        for _ in range(20):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            we0 = 1.2*u
            R0 = rot_from_quat(rng.normal(size=4))
            w0 = wr + we0
            rp = []
            rr = []
            for t in horizons:
                n = int(round(t/dt))
                Rt = true_R(R0, w0, t)
                zp = rk4(Ac, gm.Psi(R0, np.zeros(3), w0, np.zeros(3))[core], dt, n)
                Rp = proj(zp[1:10].reshape(3, 3))
                Rrt = R0 @ expm(t*hat(wr))                      # plan R_r(t); R_e(0) = I
                zr = rk4(Aref, core52(np.eye(3), np.zeros(3), we0, np.zeros(3)), dt, n)
                Re = proj(zr[1:10].reshape(3, 3))
                rp.append(angle(Rp, Rt))
                rr.append(angle(Rrt @ Re, Rt))
            res_p.append(rp)
            res_r.append(rr)
        mp = np.median(res_p, 0)
        mr = np.median(res_r, 0)
        lost = mp[1] > 130
        p04 = 'lost' if lost else f'{mp[2]:5.1f}'
        print(f'   {Om:6d}    | {mp[0]:5.2f}  {mp[1]:6.1f}  {p04:>6s}  | {mr[0]:5.2f}   {mr[1]:5.2f}   {mr[2]:5.2f}')
    print('   "lost": the error exceeds 130 deg by 0.2 s.')


if __name__ == '__main__':
    main()
