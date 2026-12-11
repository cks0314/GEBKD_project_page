"""Path-tracking videos of the simulations: BMPC, NMPC and KQ-LMPC side by side, real time.

Reads results/runs/<path>_<controller>.pkl written by run_simulation.py. Each frame shows the
three controllers in 3D (trail, quadrotor body, thrust axis, dashed reference) and a log-scale
position-error strip. Needs ffmpeg on the PATH.

    python scripts/make_video.py --path "Satellite Orbit"
    python scripts/make_video.py --all          # one video per path + all paths concatenated
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from gebkcd.references import PATHS, ref_fn, envelope, slug, run_length   # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.linewidth': 0.8})
CTRL = [('bmpc', '#2f6fd0', 'BMPC (ours)'), ('nmpc', '#1b9e5a', 'NMPC (exact plant)'), ('kq', '#eb6834', 'KQ-LMPC')]
FPS, DT = 25, 0.02
STEP = int(round(1/(FPS*DT)))            # simulation samples per video frame -> real time
ARM = 0.24                               # drawn arm length (m)


def body(R, p):
    """Quadrotor X-frame: two arms, four rotor discs and the thrust axis, in world coordinates."""
    segs = []
    for ang in (np.pi/4, 3*np.pi/4):
        d = np.array([np.cos(ang), np.sin(ang), 0])*ARM
        segs.append(np.array([p - R @ d, p + R @ d]))
    th = np.linspace(0, 2*np.pi, 25)
    rotors = []
    for ang in (np.pi/4, 3*np.pi/4, 5*np.pi/4, 7*np.pi/4):
        ctr = np.array([np.cos(ang), np.sin(ang), 0])*ARM
        circ = np.stack([ctr[0] + 0.09*np.cos(th), ctr[1] + 0.09*np.sin(th), np.full_like(th, 0.015)], 1)
        rotors.append(p + circ @ R.T)
    axis = np.array([p, p + R[:, 2]*0.2])
    return segs, rotors, axis


def render(name, runs, out, limit=None):
    D = {}
    for k, _, _ in CTRL:
        with open(os.path.join(runs, f'{slug(name)}_{k}.pkl'), 'rb') as fh:
            D[k] = pickle.load(fh)
    r, _ = ref_fn(name)
    Tend = run_length(name)
    ref = np.array([r(t)[0] for t in np.arange(0, Tend, DT)])
    env = envelope(name)
    lo, hi = ref.min(0), ref.max(0)
    c = (lo + hi)/2
    rad = np.maximum((hi - lo)/2, 0.15)*1.22

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor='white')
    fig.text(0.03, 0.955, name, fontsize=26, weight='bold', va='center')
    fig.text(0.03, 0.915, f'Simulation  ·  reference peak speed {env["v"]:.1f} m/s, body rate {env["w"]:.1f} rad/s, '
             f'tilt {env["tilt"]:.0f}°  ·  nominal rigid-body plant', fontsize=14, color='#444444', va='center')
    ttxt = fig.text(0.97, 0.955, '', fontsize=22, ha='right', va='center', family='DejaVu Sans Mono')
    fig.text(0.97, 0.915, 'real time', fontsize=14, ha='right', va='center', color='#444444')

    A = []
    for j, (k, col, lab) in enumerate(CTRL):
        ax = fig.add_axes([0.012 + j*0.33, 0.27, 0.30, 0.56], projection='3d')
        ax.computed_zorder = False
        ax.set_xlim(c[0]-rad[0], c[0]+rad[0])
        ax.set_ylim(c[1]-rad[1], c[1]+rad[1])
        ax.set_zlim(c[2]-rad[2], c[2]+rad[2])
        ax.set_box_aspect((rad[0], rad[1], rad[2]))
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_major_locator(plt.MaxNLocator(3))
            a.pane.set_facecolor((0.97, 0.97, 0.97, 1))
            a.pane.set_edgecolor('#cccccc')
        ax.tick_params(labelsize=9, pad=0)
        ax.set_xlabel('x (m)', fontsize=10, labelpad=-4)
        ax.set_ylabel('y (m)', fontsize=10, labelpad=-4)
        ax.set_zlabel('z (m)', fontsize=10, labelpad=-2)
        ax.plot(*ref.T, color='black', ls='--', lw=1.0, alpha=0.75, zorder=1)
        trail, = ax.plot([], [], [], color=col, lw=1.8, alpha=0.9, zorder=3)
        arms = [ax.plot([], [], [], color='#222222', lw=3.4, zorder=5)[0] for _ in range(2)]
        rot = [ax.plot([], [], [], color=col, lw=2.6, zorder=6)[0] for _ in range(4)]
        thr, = ax.plot([], [], [], color='#222222', lw=2.0, zorder=5)
        cross, = ax.plot([], [], [], 'x', color=col, ms=16, mew=3, zorder=7)
        fig.text(0.17 + j*0.33, 0.865, lab, fontsize=18, color=col, weight='bold', ha='center')
        etxt = fig.text(0.17 + j*0.33, 0.835, '', fontsize=14, ha='center', color='#333333', family='DejaVu Sans Mono')
        A.append(dict(k=k, ax=ax, trail=trail, arms=arms, rot=rot, thr=thr, cross=cross, etxt=etxt, col=col))

    ae = fig.add_axes([0.06, 0.075, 0.90, 0.17])
    ae.set_yscale('log')
    ae.set_xlim(0, Tend)
    ae.set_ylim(1e-2, 1e3)
    ae.set_xlabel('time (s)', fontsize=13)
    ae.set_ylabel('position error (cm)', fontsize=13)
    ae.grid(alpha=0.3, lw=0.6, which='major')
    ae.tick_params(labelsize=11)
    for s in ('top', 'right'):
        ae.spines[s].set_visible(False)
    EL = {}
    for k, col, lab in CTRL:
        EL[k], = ae.plot([], [], color=col, lw=1.8, label=lab, zorder={'kq': 2, 'nmpc': 3, 'bmpc': 4}[k])
    ae.plot([], [], color='black', ls='--', lw=1.0, label='reference (3D panels)')
    ae.legend(loc='upper right', frameon=False, fontsize=11, ncol=4)
    cur = ae.axvline(0, color='#888888', lw=1.0)

    def inb(pt):
        return np.all(np.abs(pt - c) <= rad)

    nframes = int(np.ceil(Tend/(STEP*DT)))
    if limit:
        nframes = min(nframes, int(limit*FPS))
    hold = int(2.0*FPS)
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                             '-s', '1920x1080', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                             '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    az0 = -60
    for f in range(nframes + hold):
        fi = min(f, nframes - 1)
        i = (fi + 1)*STEP
        t = i*DT
        ttxt.set_text(f't = {t:5.2f} s')
        for a in A:
            o = D[a['k']]
            n = min(i, len(o['tr']))
            tr = o['tr'][:n]
            ok = np.array([inb(q) for q in tr]) if n else np.zeros(0, bool)
            stop = np.where(~ok)[0][0] if (n and not ok.all()) else n
            if stop:
                a['trail'].set_data_3d(*tr[:stop].T)
            else:
                a['trail'].set_data_3d([], [], [])
            diverged = o['div'] and i >= len(o['tr'])
            if stop and not diverged and stop == n:
                segs, rotors, axis = body(o['Rs'][n-1], tr[n-1])
                for ln, s in zip(a['arms'], segs):
                    ln.set_data_3d(*s.T)
                for ln, s in zip(a['rot'], rotors):
                    ln.set_data_3d(*s.T)
                a['thr'].set_data_3d(*axis.T)
                a['etxt'].set_text(f'error {100*o["er"][n-1]:6.2f} cm')
            else:
                for ln in a['arms'] + a['rot'] + [a['thr']]:
                    ln.set_data_3d([], [], [])
                if stop:
                    a['cross'].set_data_3d(*tr[stop-1][:, None])
                a['etxt'].set_text(f'diverged at t = {o["tdiv"]:.1f} s')
                a['etxt'].set_color(a['col'])
            a['ax'].view_init(elev=24, azim=az0 + 25*fi/max(nframes-1, 1))
            tt = np.arange(1, n+1)*DT
            EL[a['k']].set_data(tt, np.maximum(100*o['er'][:n], 1e-3))
        cur.set_xdata([t, t])
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print('wrote', os.path.relpath(out), nframes + hold, 'frames', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', help='one path name, e.g. "Satellite Orbit"')
    ap.add_argument('--all', action='store_true', help='all six paths and a concatenated video')
    ap.add_argument('--runs', default=os.path.join(ROOT, 'results', 'runs'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'videos'))
    ap.add_argument('--seconds', type=float, help='render only the first S seconds (preview)')
    a = ap.parse_args()
    if shutil.which('ffmpeg') is None:
        sys.exit('ffmpeg not found on PATH')
    os.makedirs(a.out, exist_ok=True)
    names = list(PATHS) if a.all else [a.path]
    if names == [None]:
        ap.error('give --path NAME or --all')
    files = []
    for n in names:
        f = os.path.join(a.out, f'sim_{slug(n)}.mp4')
        render(n, a.runs, f, a.seconds)
        files.append(f)
    if a.all:
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
            for f in files:
                fh.write(f"file '{os.path.abspath(f)}'\n")
            lst = fh.name
        out = os.path.join(a.out, 'sim_all_paths.mp4')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst,
                        '-c', 'copy', '-movflags', '+faststart', out], check=True)
        os.unlink(lst)
        print('wrote', os.path.relpath(out))


if __name__ == '__main__':
    main()
