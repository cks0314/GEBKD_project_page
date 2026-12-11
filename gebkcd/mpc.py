"""Shared Gauss-Newton tracking MPC.

The same cost, input bounds, horizon, solver and number of iterations are used for every
controller; only the prediction model (`gebkcd.predictors`, `gebkcd.kq_lmpc`) changes.

Cost over the horizon k = 1..H (all terms are least-squares residuals):

    || y(x_k) - y_ref,k ||^2  +  || Su (u_k - u_ref,k) ||^2

with y_ref,k = [Wp p_ref, Wv v_ref, 0 (body rate), 0 (R_21), Wb b3_ref], where
b3_ref = (a_ref + g e3)/|a_ref + g e3| is the differentially-flat thrust axis and
u_ref,k = [m |a_ref + g e3|, 0, 0, 0].

Each control step runs `iters` Gauss-Newton iterations. Every iteration rolls the predictor
forward from the measured state, accumulates the exact input sensitivities S = dx_k/dU,
solves the regularised normal equations and clips U to the bounds. The solution is
warm-started by shifting it one step.
"""
import numpy as np

from .predictors import NR, Weights, BilinearKoopmanPredictor, RigidBodyPredictor

E3 = np.array([0, 0, 1.])


class MPCConfig:
    """Settings used for every simulation in the paper."""

    def __init__(self, m, J, g=9.81, H=12, dt=0.02, iters=3, weights=None,
                 ST=0.05, Stau=1.0, tau_max=1.5, T_max_factor=4.0, reg=1e-6):
        self.m, self.J, self.g = m, np.asarray(J, float), g
        self.H, self.dt, self.iters, self.reg = H, dt, iters, reg
        self.weights = weights if weights is not None else Weights()
        self.Su = np.diag([ST, Stau, Stau, Stau])
        self.umin = np.array([0.0, -tau_max, -tau_max, -tau_max])
        self.umax = np.array([T_max_factor*m*g, tau_max, tau_max, tau_max])


def make_predictor(kind, cfg, fast_kq=False):
    """kind: 'bmpc' (GE-BKCD), 'nmpc' (exact rigid body) or 'kq' (KQ-LMPC baseline)."""
    args = (cfg.m, cfg.J, cfg.g, cfg.dt, cfg.weights)
    if kind == 'bmpc':
        return BilinearKoopmanPredictor(*args)
    if kind == 'nmpc':
        return RigidBodyPredictor(*args)
    if kind == 'kq':
        from .kq_lmpc import KQLMPCPredictor
        return KQLMPCPredictor(*args, fast=fast_kq)
    raise ValueError(kind)


class GaussNewtonMPC:
    def __init__(self, predictor, cfg):
        self.pred = predictor
        self.cfg = cfg

    def hover_guess(self, a_ref):
        """Initial input sequence: flat thrust for acceleration a_ref, zero torque."""
        c = self.cfg
        return np.tile(np.array([c.m*np.linalg.norm(a_ref + c.g*E3), 0, 0, 0]), (c.H, 1))

    def solve(self, state, U, refs, iters=None):
        """One control step.

        state : measured (R, p, w, v)
        U     : (H, 4) warm start
        refs  : list of H tuples (p_ref, v_ref, a_ref) at t + dt, ..., t + H dt
        Returns the optimised (H, 4) input sequence.
        """
        c = self.cfg
        H, m, g, Su = c.H, c.m, c.g, c.Su
        W = c.weights
        pred = self.pred
        iters = c.iters if iters is None else iters
        for _ in range(iters):
            x = pred.lift(state)
            Jac = np.zeros((NR*H + 4*H, 4*H))
            res = np.zeros(NR*H + 4*H)
            S = np.zeros((pred.n, 4*H))
            for k in range(H):
                x, Ad, Bd = pred.step(x, U[k], k, state)
                S = Ad @ S
                S[:, 4*k:4*k+4] += Bd
                pr, vr, ar = refs[k]
                F = ar + g*E3
                b3 = F/np.linalg.norm(F)
                tgt = np.concatenate([W.Wp*pr, W.Wv*vr, np.zeros(4), W.Wb*b3])
                y, D = pred.output(x)
                res[NR*k:NR*k+NR] = y - tgt
                Jac[NR*k:NR*k+NR, :] = D @ S
                ur = np.array([m*np.linalg.norm(F), 0, 0, 0])
                res[NR*H+4*k:NR*H+4*k+4] = Su @ (U[k] - ur)
                Jac[NR*H+4*k:NR*H+4*k+4, 4*k:4*k+4] = Su
            dU = np.linalg.solve(Jac.T @ Jac + c.reg*np.eye(4*H), -Jac.T @ res)
            U = np.clip(U + dU.reshape(H, 4), c.umin, c.umax)
        return U
