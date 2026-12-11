"""The drift remainder e_f and its bound (Proposition 12).

    e_f(x) = dPsi/dt|_drift - L_f Psi(x)

is nonzero only on C6, C7, C8, C9 and Cq. Proposition 12 bounds it by

    e_bar(|w|, |v|) = c_q |w| + c6 |w|^2 + sqrt(2) |w||v| + c_J |w|^2 |v| + 2 c_J |w|^3,
    c6 = sqrt(2) + sqrt(3) c_J,

where c_J = sup |J^-1 (a x J a)| over unit a (1/3 for J = diag(.02,.03,.04)) and c_q is the
largest gain of the Cq block (c_q <= sqrt(10) in general; numerically c_q^2 = 25/8 for this
dictionary, found here by maximisation from random starts).

The script
  1. maximises the Cq gain over SO(3) (c_q = 5/(2 sqrt 2)),
  2. checks the closed-form remainder blocks against e_f computed from the model,
  3. samples SO(3) x {|w| <= 6, |v| <= 5}: worst ratio |e_f| / bound and per-block ratios,
  4. reports the largest remainder per class at |w| = 6 rad/s, |v| = 5 m/s.

    python scripts/remainder_bound.py
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from gebkcd import model as gm           # noqa: E402
from gebkcd.so3 import hat, rot_from_quat as Rq   # noqa: E402

J = gm.SIM_INERTIA
Ji = np.linalg.inv(J)
Q = gm.Q


def Mq(R):
    """Gain of the Cq remainder block: e_q = Mq(R) w."""
    cols = []
    for e in np.eye(3):
        dR = R @ hat(e)
        cols.append([dR[a-1, b-1]*R[c-1, 2] + R[a-1, b-1]*dR[c-1, 2] for a, b, c in Q])
    return np.array(cols).T


def blocks(R, w, v):
    """Closed-form remainder blocks (w_f = -J^-1 (w x J w) is the drift part of dw/dt)."""
    wd = -Ji @ np.cross(w, J @ w)
    dR = R @ hat(w)
    e6 = np.array([dR[i, j]*w[k] + R[i, j]*wd[k] for i in range(3) for j in range(3) for k in range(3)])
    e7 = np.array([dR[i, j]*v[k] for i in range(3) for j in range(3) for k in range(3)])
    e8 = np.array([wd[a]*w[b] + w[a]*wd[b] for a in range(3) for b in range(a, 3)])
    e9 = np.array([wd[a]*v[b] for a in range(3) for b in range(3)])
    return dict(q=Mq(R) @ w, C6=e6, C7=e7, C8=e8, C9=e9)


def main():
    rng = np.random.default_rng(2)

    # 1. c_q
    best = 0
    arg = None
    for _ in range(60):
        r = minimize(lambda q: -np.linalg.norm(Mq(Rq(q)), 2), rng.normal(size=4), method='Nelder-Mead',
                     options={'xatol': 1e-12, 'fatol': 1e-14, 'maxiter': 6000})
        if -r.fun > best:
            best = -r.fun
            arg = Rq(r.x)
    print(f'1. max Cq gain over SO(3): c_q = {best:.12f},  c_q^2 = {best**2:.12f}  (25/8 = 3.125)')
    print('   attained at R* =\n', np.round(arg, 4))
    cJ = 1/3
    cq = 5/(2*np.sqrt(2))
    c6 = np.sqrt(2) + np.sqrt(3)*cJ

    def bound(W, V):
        return cq*W + c6*W*W + np.sqrt(2)*W*V + cJ*W*W*V + 2*cJ*W**3

    # 2. closed-form blocks against the model's remainder
    mdl = gm.build_model(gm.SIM_MASS, J, gm.GRAVITY)
    IDX = gm.IDX
    rows = dict(C6=[i for k, i in IDX.items() if k[0] == 'Rw'], C7=[i for k, i in IDX.items() if k[0] == 'Rv'],
                C8=[i for k, i in IDX.items() if k[0] == 'ww'], C9=[i for k, i in IDX.items() if k[0] == 'wv'],
                q=[i for k, i in IDX.items() if k[0] == 'q'])
    chk = np.random.default_rng(7)
    err = 0
    for _ in range(200):
        R = Rq(chk.normal(size=4))
        p, w, v = chk.normal(size=3), chk.normal(size=3)*2, chk.normal(size=3)*2
        ef = gm.dPsi_dt(mdl, R, p, w, v, 0, np.zeros(3), h=1e-2) - mdl.Lf @ gm.Psi(R, p, w, v)
        b = blocks(R, w, v)
        err = max(err, max(np.abs(ef[rows[k]] - b[k]).max() for k in rows))
        others = [i for i in range(gm.N) if all(i not in r for r in rows.values())]
        err = max(err, np.abs(ef[others]).max())
    print(f'2. closed-form blocks vs model remainder: max difference {err:.1e}')

    # 3. bound over SO(3) x {|w| <= 6, |v| <= 5}
    worst = 0
    blk = {k: 0 for k in ['q', 'C6', 'C7', 'C8', 'C9']}
    for _ in range(120000):
        R = Rq(rng.normal(size=4))
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        W = rng.uniform(0, 6)
        V = rng.uniform(0, 5)
        b = blocks(R, W*u, V*d)
        tot = np.sqrt(sum(np.sum(x**2) for x in b.values()))
        worst = max(worst, tot/bound(W, V))
        tb = dict(q=cq*W, C6=c6*W*W, C7=np.sqrt(2)*W*V, C8=2*cJ*W**3, C9=cJ*W*W*V)
        for k in blk:
            if tb[k] > 1e-9:
                blk[k] = max(blk[k], np.linalg.norm(b[k])/tb[k])
    print(f'3. worst |e_f| / bound over |w| <= 6, |v| <= 5: {worst:.3f}')
    print('   per-block worst ratio (<= 1):', {k: round(float(v), 4) for k, v in blk.items()})

    # 4. per-class maximum
    mxc = dict(C6=0, C7=0, C8=0, C9=0, q=0)
    for _ in range(4000):
        R = Rq(rng.normal(size=4))
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        b = blocks(R, 6*u, 5*d)
        for k in mxc:
            mxc[k] = max(mxc[k], np.linalg.norm(b[k]))
    print('4. per-class max at |w| = 6, |v| = 5:', {k: round(float(v), 1) for k, v in mxc.items()},
          ' bound(6, 5) =', round(bound(6, 5), 1))


if __name__ == '__main__':
    main()
