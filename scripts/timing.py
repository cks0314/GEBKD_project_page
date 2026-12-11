"""Computation time per control step: BMPC vs NMPC.

Same solver, cost, horizon and iteration count for both controllers, equally optimised numpy.
Single process, closed loop, 150 steps on each of the six references; timing stops once a
controller loses the path (error > 0.5 m). Absolute times depend on the machine; compare ratios.

    python scripts/timing.py
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np                       # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')
from gebkcd.closed_loop import default_config              # noqa: E402
from gebkcd.mpc import GaussNewtonMPC, make_predictor      # noqa: E402
from gebkcd.references import PATHS, ref_fn, flat_attitude  # noqa: E402
from gebkcd.rigid_body import RigidBody                    # noqa: E402


def run_times(kind, name, iters, nsteps=150):
    cfg = default_config()
    mpc = GaussNewtonMPC(make_predictor(kind, cfg), cfg)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--steps', type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    f = os.path.join(a.results, 'timing.pkl')
    out = {}
    for iters in (1, 3):
        for kind in ('nmpc', 'bmpc'):
            t = np.concatenate([run_times(kind, n, iters, a.steps) for n in PATHS])
            out[(kind, iters)] = t
            print(f'iters {iters}  {kind:5s} median {np.median(t):6.2f} ms  p99 {np.percentile(t, 99):6.2f} ms  '
                  f'n {len(t)}', flush=True)
    with open(f, 'wb') as fh:
        pickle.dump(out, fh)
    for iters in (1, 3):
        b = np.median(out[('bmpc', iters)])
        print(f"iters {iters}: NMPC / BMPC median time per step = {np.median(out[('nmpc', iters)])/b:.2f}")


if __name__ == '__main__':
    main()
