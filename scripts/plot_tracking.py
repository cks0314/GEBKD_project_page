"""Fig. 3 (closed-loop paths in 3D) and Fig. 4 (position error vs time).

Reads results/runs/<path>_<controller>.pkl written by run_simulation.py.
The paper shows five of the six paths (Aggressive 3D (II) is in Table IV only); use
--paths to choose.

    python scripts/plot_tracking.py [--out figures/generated]
"""
import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from gebkcd.references import ref_fn, envelope, slug   # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 9, 'font.family': 'DejaVu Sans',
                     'axes.linewidth': 0.6})
PAPER_PATHS = ['Butterfly', 'Random Spline', 'Satellite Orbit', 'Aggressive 3D (I)', 'Octahedron']
CTRL = [('kq', '#eb6834', 'KQ-LMPC'), ('nmpc', '#1b9e5a', 'NMPC'), ('bmpc', '#2f6fd0', 'BMPC')]
REF = '#000000'
ZO = {'kq': 2, 'nmpc': 3, 'bmpc': 4}     # BMPC drawn on top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=os.path.join(ROOT, 'results', 'runs'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'figures', 'generated'))
    ap.add_argument('--paths', default=','.join(PAPER_PATHS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    order = a.paths.split(',')
    npan = len(order)

    def load(n, k):
        with open(os.path.join(a.runs, f'{slug(n)}_{k}.pkl'), 'rb') as fh:
            return pickle.load(fh)

    # ---- Fig. 3: paths in 3D
    fig = plt.figure(figsize=(3*npan, 3.3))
    for j, n in enumerate(order):
        ax = fig.add_subplot(1, npan, j+1, projection='3d')
        ax.computed_zorder = False
        r, T = ref_fn(n)
        tt = np.arange(0, T, 0.01)
        ref = np.array([r(t)[0] for t in tt])
        lo = ref.min(0)
        hi = ref.max(0)
        c = (lo + hi)/2
        rad = np.maximum((hi - lo)/2, 0.15)*1.25
        ax.plot(*ref.T, color=REF, ls='--', lw=0.9, label='reference', zorder=1)
        for k, col, lab in CTRL:
            tr = load(n, k)['tr']
            inb = np.all((tr >= c-rad) & (tr <= c+rad), axis=1)
            last = np.where(~inb)[0]
            stop = last[0] if len(last) else len(tr)
            ax.plot(*tr[:stop].T, color=col, lw=0.9, alpha=0.8, label=lab, zorder=ZO[k])
            if len(last):                      # left the plotted box: mark where
                ax.scatter(*tr[stop-1], color=col, s=34, marker='x', lw=1.6, zorder=6)
        ax.set_xlim(c[0]-rad[0], c[0]+rad[0])
        ax.set_ylim(c[1]-rad[1], c[1]+rad[1])
        ax.set_zlim(c[2]-rad[2], c[2]+rad[2])
        e = envelope(n)
        ax.set_title(f"{n}\n{e['v']:.1f} m/s, {e['w']:.1f} rad/s", fontsize=9, pad=0)
        ax.tick_params(labelsize=6, pad=-2)
        ax.set_box_aspect((1, 1, 0.8))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(plt.MaxNLocator(3))
    h, lab = fig.axes[0].get_legend_handles_labels()
    o = [lab.index(x) for x in ('reference', 'BMPC', 'NMPC', 'KQ-LMPC')]
    fig.axes[0].legend([h[i] for i in o], [lab[i] for i in o], frameon=False, fontsize=7, loc='upper left')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.04, wspace=0.05)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(os.path.join(a.out, 'fig_traj3d.' + ext), dpi=130)

    # ---- Fig. 4: error vs time
    fig, axs = plt.subplots(1, npan, figsize=(3*npan, 2.75))
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, order):
        for k, col, lab in CTRL:
            o = load(n, k)
            t = np.arange(1, len(o['er'])+1)*o['dtp']
            e = np.maximum(100*o['er'], 1e-3)
            ax.semilogy(t, e, color=col, lw=1.0, label=lab, zorder=ZO[k])
            if o['div']:
                ax.scatter([t[-1]], [e[-1]], color=col, marker='x', s=30, lw=1.5, zorder=5)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel('time (s)')
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel(r'$\|p-p_{\mathrm{ref}}\|$ (cm)')
    h, lab = axs[0].get_legend_handles_labels()
    o = [lab.index(x) for x in ('BMPC', 'NMPC', 'KQ-LMPC')]
    fig.legend([h[i] for i in o], [lab[i] for i in o], frameon=False, fontsize=7.5, loc='upper right', ncol=3,
               bbox_to_anchor=(0.995, 1.0))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.17, wspace=0.25)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(os.path.join(a.out, 'fig_normerror.' + ext), dpi=130)
    print('wrote', os.path.relpath(os.path.join(a.out, 'fig_traj3d.*')), 'and fig_normerror.*')


if __name__ == '__main__':
    main()
