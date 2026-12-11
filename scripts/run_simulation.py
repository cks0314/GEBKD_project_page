"""Closed-loop simulations of Table IV: six references x {NMPC, BMPC, KQ-LMPC}.

Writes results/runs/<path>_<controller>.pkl (full logs, used by plot_tracking.py and
make_video.py) and results/table4.csv, and prints the RMS position error.

    python scripts/run_simulation.py                                  # everything (~30-60 min)
    python scripts/run_simulation.py --paths Butterfly --controllers bmpc,nmpc
    python scripts/run_simulation.py --jobs 3                         # parallel processes
"""
import argparse
import csv
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
warnings.filterwarnings('ignore')

from gebkcd.closed_loop import simulate, CONTROLLERS   # noqa: E402
from gebkcd.references import PATHS, slug, envelope    # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def _one(args):
    path, kind, outdir = args
    o = simulate(kind, path)
    with open(os.path.join(outdir, f'{slug(path)}_{kind}.pkl'), 'wb') as fh:
        pickle.dump(o, fh)
    status = f"diverged at {o['tdiv']:.2f} s" if o['div'] else f"rms {o['rms']:.3f} cm"
    print(f"{path:20s} {kind:5s} {status:24s} max|w| {o['w'].max():5.2f} rad/s  "
          f"max tilt {o['tilt'].max():4.0f} deg  ({o['sec']:.0f} s wall)", flush=True)
    return path, kind, o['rms'], o['div'], o['tdiv']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paths', default=','.join(PATHS), help='comma-separated path names')
    ap.add_argument('--controllers', default='nmpc,bmpc,kq', help='comma-separated: nmpc, bmpc, kq')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    paths = a.paths.split(',')
    kinds = a.controllers.split(',')
    runs = os.path.join(a.out, 'runs')
    os.makedirs(runs, exist_ok=True)
    jobs = [(p, k, runs) for p in paths for k in kinds]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            list(ex.map(_one, jobs))
    else:
        for j in jobs:
            _one(j)

    # Table IV (only written when every run of the table is available)
    res = {}
    for p in PATHS:
        for k in CONTROLLERS:
            f = os.path.join(runs, f'{slug(p)}_{k}.pkl')
            if os.path.exists(f):
                with open(f, 'rb') as fh:
                    o = pickle.load(fh)
                res[(p, k)] = o
    if len(res) == len(PATHS)*len(CONTROLLERS):
        fn = os.path.join(a.out, 'table4.csv')
        with open(fn, 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['path', 'ref_peak_speed_mps', 'ref_peak_tilt_deg', 'ref_peak_body_rate_radps',
                         'rms_cm_NMPC', 'rms_cm_BMPC', 'rms_cm_KQLMPC', 'KQLMPC_diverged_at_s'])
            for p in PATHS:
                e = envelope(p)
                kq = res[(p, 'kq')]
                wr.writerow([p, f"{e['v']:.2f}", f"{e['tilt']:.0f}", f"{e['w']:.2f}",
                             f"{res[(p, 'nmpc')]['rms']:.3f}", f"{res[(p, 'bmpc')]['rms']:.3f}",
                             'diverged' if kq['div'] else f"{kq['rms']:.3f}",
                             f"{kq['tdiv']:.2f}" if kq['div'] else ''])
        print('wrote', os.path.relpath(fn))


if __name__ == '__main__':
    main()
