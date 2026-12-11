"""Open-loop prediction error vs initial body rate (Fig. 6a).

From hover attitude at p = (0, 0, 1) with body rate |w| along a random axis and hover thrust,
the true plant and the BMPC (40-dim core) and KQ-LMPC predictors are propagated for N steps
of 20 ms. Reported: median position error (and attitude error) over 40 random axes, and the
fraction of KQ-LMPC predictions that blow up.

    python scripts/openloop_compare.py            # N = 12 (MPC horizon, 0.24 s) and N = 50 (1 s), then plot
    python scripts/openloop_compare.py --plot-only
"""
import argparse
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')
from gebkcd.closed_loop import default_config            # noqa: E402
from gebkcd.mpc import make_predictor                    # noqa: E402
from gebkcd.rigid_body import RigidBody                  # noqa: E402

RATES = [0.25, 0.5, 0.71, 1, 1.5, 2, 3, 4, 5, 6, 8]


def geo(Ra, Rb):
    U, _, Vt = np.linalg.svd(Ra)
    Ra = U @ Vt
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1)/2, -1, 1)))


def compare(nstep, trials=40, seed=0):
    cfg = default_config()
    m, g = cfg.m, cfg.g
    bm = make_predictor('bmpc', cfg)
    kq = make_predictor('kq', cfg)
    body = RigidBody(cfg.m, cfg.J, cfg.g)
    rng = np.random.default_rng(seed)
    res = {}
    for wn in RATES:
        eb, ek, ab, ak = [], [], [], []
        dk = 0
        for _ in range(trials):
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            w = wn*ax
            R = np.eye(3)
            p = np.array([0, 0, 1.])
            v = np.zeros(3)
            u = np.array([m*g, 0, 0, 0])
            x = (R, p, w, v)
            for _ in range(nstep):
                x = body.plant_step(*x, u, cfg.dt)
            Rt, pt, _, _ = x
            z = bm.lift((R, p, w, v))
            for _ in range(nstep):
                z, _, _ = bm.step(z, u)
            eb.append(np.linalg.norm(bm.position(z) - pt))
            ab.append(geo(bm.rotation(z), Rt))
            X = kq.lift((R, p, w, v))
            ok = True
            for k in range(nstep):
                X, _, _ = kq.step(X, u, k, (R, p, w, v))
                if not np.all(np.isfinite(X)) or np.abs(X).max() > 1e6:
                    ok = False
                    break
            if ok:
                ek.append(np.linalg.norm(kq.position(X) - pt))
                ak.append(geo(kq.rotation(X), Rt))
            else:
                dk += 1
                ek.append(np.inf)
                ak.append(np.inf)
        res[wn] = dict(pb=np.median(eb), pk=np.median(ek), ab=np.median(ab), ak=np.median(ak), div=dk/trials)
        print(f"  N={nstep:3d} |w|={wn:4.2f}: position error BMPC {100*res[wn]['pb']:8.3f} cm, "
              f"KQ-LMPC {100*res[wn]['pk']:8.3f} cm  (KQ diverged {res[wn]['div']:.0%})", flush=True)
    return res


def plot(a, b, out):
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 8, 'font.family': 'DejaVu Sans',
                         'axes.linewidth': 0.6})
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for d, ls, lab in [(a, '-', '0.24 s (MPC horizon)'), (b, '--', '1 s')]:
        r = sorted(d)
        pb = [100*d[x]['pb'] for x in r]
        pk = [100*d[x]['pk'] for x in r]
        ax.semilogy(r, pb, ls, color='#2a78d6', marker='o', ms=3, lw=1.1, label=f'BMPC, {lab}')
        rk = [x for x, y in zip(r, pk) if np.isfinite(y)]
        yk = [y for y in pk if np.isfinite(y)]
        ax.semilogy(rk, yk, ls, color='#eb6834', marker='s', ms=3, lw=1.1, label=f'KQ-LMPC, {lab}')
        rd = [x for x, y in zip(r, pk) if not np.isfinite(y)]
        if rd:
            ax.scatter(rd, [3e3]*len(rd), marker='x', color='#eb6834', s=25, lw=1.3, zorder=5)
    ax.axvline(1/np.sqrt(2), color='0.5', lw=0.8, ls=':')
    ax.text(0.78, 2e-2, r'$1/\sqrt{2}$', fontsize=7, color='0.4')
    ax.text(5.2, 1.6e3, 'diverged', fontsize=7, color='#eb6834')
    ax.set_xlabel(r'initial body rate $\|\omega\|$ (rad/s)')
    ax.set_ylabel('position prediction error (cm)')
    ax.set_ylim(5e-3, 6e3)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=2)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.33)
    for e in ('pdf', 'svg', 'png'):
        fig.savefig(f'{out}.{e}', dpi=200)
    print('wrote', os.path.relpath(out) + '.{pdf,svg,png}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures', 'generated'))
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    f12 = os.path.join(a.results, 'openloop_N12.pkl')
    f50 = os.path.join(a.results, 'openloop_N50.pkl')
    if not a.plot_only:
        for n, f in ((12, f12), (50, f50)):
            res = compare(n)
            with open(f, 'wb') as fh:
                pickle.dump(res, fh)
    with open(f12, 'rb') as fh:
        d12 = pickle.load(fh)
    with open(f50, 'rb') as fh:
        d50 = pickle.load(fh)
    ratio = [d12[w]['pk']/d12[w]['pb'] for w in RATES if np.isfinite(d12[w]['pk'])]
    print(f'over the MPC horizon, KQ-LMPC / BMPC position error: {min(ratio):.0f}x to {max(ratio):.0f}x')
    plot(d12, d50, os.path.join(a.out, 'fig_olcompare'))


if __name__ == '__main__':
    main()
