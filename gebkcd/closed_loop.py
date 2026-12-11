"""Closed-loop tracking simulation (Section IX of the paper).

`simulate(kind, path)` flies one reference with one controller:
  * the plant is the exact rigid body (RK4 at 2 ms, SO(3) re-projection), nominal parameters;
  * the controller solves the shared Gauss-Newton MPC every dt = 20 ms and applies u_0;
  * the vehicle starts on the reference with the flat attitude and zero body rate;
  * a run counts as diverged when the position error exceeds 5 m, the state or input stops
    being finite, or the linear solve fails;
  * the RMS position error skips the first second.
"""
import time

import numpy as np

from .model import SIM_MASS, SIM_INERTIA, GRAVITY
from .mpc import MPCConfig, GaussNewtonMPC, make_predictor
from .references import ref_fn, run_length, flat_attitude
from .rigid_body import RigidBody

CONTROLLERS = {'bmpc': 'BMPC (GE-BKCD)', 'nmpc': 'NMPC', 'kq': 'KQ-LMPC'}


def default_config():
    return MPCConfig(SIM_MASS, SIM_INERTIA, GRAVITY)


def simulate(kind, path, cfg=None, duration=None, t_skip=1.0, diverge_at=5.0, fast_kq=False, verbose=False):
    """Run one closed loop. Returns a dict with

    tr (positions), Rs (attitudes), ts (times), er (position error), w, tilt, speed,
    U (applied inputs), rms (cm, inf if diverged), div, tdiv, sec (wall time), steps.
    """
    cfg = cfg or default_config()
    pred = make_predictor(kind, cfg, fast_kq=fast_kq)
    mpc = GaussNewtonMPC(pred, cfg)
    body = RigidBody(cfg.m, cfg.J, cfg.g)
    H, dt = cfg.H, cfg.dt
    r, T = ref_fn(path)
    Tend = duration if duration is not None else run_length(path)

    p, v, a = r(0)
    R = flat_attitude(a, cfg.g)
    w = np.zeros(3)
    U = mpc.hover_guess(a)
    tr, Rs, ts, er, wn, tl, sp, Ua = [], [], [], [], [], [], [], []
    t0 = time.time()
    div = False
    tdiv = None
    nsteps = int(round(Tend/dt))
    for k in range(nsteps):
        t = k*dt
        refs = [r(t + (j+1)*dt) for j in range(H)]
        U = mpc.solve((R, p, w, v), U, refs)
        try:
            if not np.all(np.isfinite(U)):
                raise FloatingPointError
            R, p, w, v = body.plant_step(R, p, w, v, U[0], dt)
            Ua.append(U[0].copy())
            U = np.vstack([U[1:], U[-1:]])
        except (np.linalg.LinAlgError, FloatingPointError):
            div = True
            tdiv = t
            break
        e = np.linalg.norm(p - r(t + dt)[0])
        tr.append(p.copy())
        Rs.append(R.copy())
        ts.append(t + dt)
        er.append(e)
        wn.append(np.linalg.norm(w))
        tl.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        sp.append(np.linalg.norm(v))
        if not np.isfinite(e) or e > diverge_at:
            div = True
            tdiv = t
            break
        if verbose and k % 50 == 0:
            print(f'  {path} {kind} t={t:6.2f}s  err={100*e:7.3f} cm', flush=True)
    er = np.array(er)
    n0 = int(t_skip/dt)
    out = dict(path=path, kind=kind, tr=np.array(tr), Rs=np.array(Rs), ts=np.array(ts), er=er, dtp=dt,
               div=div, tdiv=tdiv, sec=time.time()-t0, steps=len(er), T=T, Tend=Tend,
               w=np.array(wn), tilt=np.array(tl), speed=np.array(sp), U=np.array(Ua))
    out['rms'] = np.inf if div else (100*np.sqrt(np.mean(er[n0:]**2)) if len(er) > n0 else np.nan)
    return out
