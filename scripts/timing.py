"""Computation time per control step (Fig. 6b).

Same solver, cost, horizon and iteration count for all three controllers, equally optimised
numpy for every predictor (KQ-LMPC uses the numpy calB and the analytic output Jacobian,
`fast=True`). Single process, closed loop, 150 steps on each of the six references; timing
stops once a controller loses the path (error > 0.5 m). Absolute times depend on the
machine; the paper reports ratios.

    python scripts/timing.py              # measure, then plot
    python scripts/timing.py --plot-only
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.colors import to_rgb     # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')
from gebkcd.closed_loop import default_config              # noqa: E402
from gebkcd.mpc import GaussNewtonMPC, make_predictor      # noqa: E402
from gebkcd.references import PATHS, ref_fn, flat_attitude  # noqa: E402
from gebkcd.rigid_body import RigidBody                    # noqa: E402


def run_times(kind, name, iters, nsteps=150):
    cfg = default_config()
    mpc = GaussNewtonMPC(make_predictor(kind, cfg, fast_kq=True), cfg)
    body = RigidBody(cfg.m, cfg.J, cfg.g)
    r, T = ref_fn(name)
    p, v, a = r(0)
    R = flat_attitude(a)
    w = np.zeros(3)
    U = mpc.hover_guess(a)
    ts = []
    for k in range(nsteps):
        t = k*cfg.dt
        refs = [r(t + (j+1)*cfg.dt) for j in range(cfg.H)]
        t0 = time.perf_counter()
        U = mpc.solve((R, p, w, v), U, refs, iters=iters)
        ts.append(time.perf_counter() - t0)
        if not np.all(np.isfinite(U)):
            break
        try:
            R, p, w, v = body.plant_step(R, p, w, v, U[0], cfg.dt)
        except Exception:
            break
        U = np.vstack([U[1:], U[-1:]])
        if np.linalg.norm(p - r(t + cfg.dt)[0]) > 0.5:
            break
    return np.array(ts)*1e3


def plot(d, out):
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 8, 'font.family': 'DejaVu Sans',
                         'axes.linewidth': 0.6})
    C = [('nmpc', 'NMPC', '#1b9e5a'), ('bmpc', 'BMPC', '#2f6fd0'), ('kq', 'KQ-LMPC', '#eb6834')]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    top = 0
    for it in (1, 3):
        data = [d[(k, it)] for k, _, _ in C]
        bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.42, patch_artist=True, showfliers=False,
                        medianprops=dict(color='k', lw=1), whis=(1, 99))
        for b, (_, _, col) in zip(bp['boxes'], C):
            b.set_facecolor((*to_rgb(col), 0.85))
            b.set_edgecolor(col)
            b.set_lw(0.9)
        for w_ in bp['whiskers'] + bp['caps']:
            w_.set_color('0.35')
            w_.set_lw(0.8)
        base = np.median(d[('bmpc', it)])
        for p, x in zip([1, 2, 3], data):
            top = max(top, np.percentile(x, 99))
            ax.text(p+0.25, np.median(x), f"{np.median(x)/base:.1f}$\\times$", ha='left', va='center', fontsize=6.5)
            ax.text(p-0.25, np.median(x), f"{it} it.", ha='right', va='center', fontsize=6, color='0.4')
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([n for _, n, _ in C], fontsize=7)
    ax.set_xlim(0.4, 3.75)
    ax.set_ylim(0, top*1.08)
    ax.set_ylabel('time per control step (ms)', fontsize=7)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    fig.tight_layout(pad=0.25)
    for e in ('pdf', 'svg', 'png'):
        fig.savefig(f'{out}.{e}', dpi=220)
    print('wrote', os.path.relpath(out) + '.{pdf,svg,png}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures', 'generated'))
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.results, 'timing.pkl')
    if not a.plot_only:
        out = {}
        for iters in (1, 3):
            for kind in ('nmpc', 'bmpc', 'kq'):
                t = np.concatenate([run_times(kind, n, iters, a.steps) for n in PATHS])
                out[(kind, iters)] = t
                print(f'iters {iters}  {kind:5s} median {np.median(t):6.2f} ms  p99 {np.percentile(t, 99):6.2f} ms  '
                      f'n {len(t)}', flush=True)
        with open(f, 'wb') as fh:
            pickle.dump(out, fh)
    with open(f, 'rb') as fh:
        out = pickle.load(fh)
    for iters in (1, 3):
        b = np.median(out[('bmpc', iters)])
        print(f"iters {iters}: relative to BMPC  NMPC {np.median(out[('nmpc', iters)])/b:.2f}  "
              f"KQ-LMPC {np.median(out[('kq', iters)])/b:.2f}")
    plot(out, os.path.join(a.out, 'fig_comptime'))


if __name__ == '__main__':
    main()
