"""The drift remainder e_f and its bound (Proposition 12, Fig. 5).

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
  4. draws Fig. 5: (a) |e_f| vs |w| at |v| = 2 m/s against the bound, (b) per-class maximum.

    python scripts/remainder_bound.py [--out figures/generated]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from scipy.optimize import minimize      # noqa: E402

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
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures', 'generated'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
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

    # 4. figure
    Ws = np.linspace(0.05, 6, 60)
    mx = []
    md = []
    for W in Ws:
        vals = []
        for _ in range(400):
            R = Rq(rng.normal(size=4))
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            b = blocks(R, W*u, 2*d)
            vals.append(np.sqrt(sum(np.sum(x**2) for x in b.values())))
        mx.append(max(vals))
        md.append(np.median(vals))
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 8, 'font.family': 'sans-serif',
                         'axes.linewidth': 0.6})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    a1.plot(Ws, bound(Ws, 2), color='k', lw=1.4, label='bound (Prop. 12)')
    a1.plot(Ws, mx, color='#E8900C', lw=1.4, label='measured max')
    a1.plot(Ws, md, color='#E8900C', lw=1.0, ls='--', label='measured median')
    a1.set_yscale('log')
    a1.set_xlabel(r'angular rate $\|\omega\|$ (rad/s)')
    a1.set_ylabel(r'remainder $\|e_f\|$')
    a1.set_title(r'(a) Remainder vs. bound ($\|v\|=2$ m/s)', fontsize=8.5)
    a1.legend(frameon=False, fontsize=7)
    a1.grid(True, ls=':', lw=0.4)
    cls = ['$C_1$', '$C_2$', '$C_3$', '$C_4$', '$C_5$', '$C_6$', '$C_7$', '$C_8$', '$C_9$', '$C_{10}$', '$C_q$']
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
    h = [0, 0, 0, 0, 0, mxc['C6'], mxc['C7'], mxc['C8'], mxc['C9'], 0, mxc['q']]
    cols = ['#2e7d32' if x == 0 else '#E8900C' for x in h]
    a2.bar(range(11), [max(x, 0.02) for x in h], color=cols, edgecolor='k', lw=0.4)
    a2.set_yscale('log')
    a2.set_xticks(range(11))
    a2.set_xticklabels(cls, fontsize=7)
    a2.set_ylabel(r'max $\|e_f\|$ per class')
    a2.set_title(r'(b) Confinement ($\|\omega\|=6$, $\|v\|=5$)', fontsize=8.5)
    for i, x in enumerate(h):
        if x == 0:
            a2.text(i, 0.03, '0', ha='center', va='bottom', fontsize=7, color='#2e7d32')
    a2.grid(True, axis='y', ls=':', lw=0.4)
    for ax in (a1, a2):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(a.out, 'fig_remainder')
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(f'{out}.{ext}', dpi=200)
    print('4. per-class max at |w| = 6, |v| = 5:', {k: round(float(v), 1) for k, v in mxc.items()},
          ' bound(6, 5) =', round(bound(6, 5), 1))
    print('   wrote', os.path.relpath(out) + '.{pdf,png,svg}')


if __name__ == '__main__':
    main()
