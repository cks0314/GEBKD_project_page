"""Prediction models for the shared Gauss-Newton MPC (`gebkcd.mpc`).

Every predictor exposes the same three methods, so that the MPC, its cost, bounds and solver
are identical for all controllers and only the prediction model differs:

    x0          = pred.lift(state)              # state = (R, p, w, v)
    xn, Ad, Bd  = pred.step(x, u, k, state)     # one dt step and its exact sensitivities
    y, D        = pred.output(x)                # weighted tracked output and dy/dx

The tracked output (13 entries) is

    y = [Wp p, Wv v, Ww w, Wy R_21, Wb R e3],

i.e. position, velocity, body rate, a yaw-fixing entry and the thrust axis b3 = R e3.

BilinearKoopmanPredictor : BMPC, the 40-dim lossless core of the GE-BKCD model.
RigidBodyPredictor       : NMPC, the exact 18-state rigid body.
(KQ-LMPC lives in gebkcd.kq_lmpc.)
"""
import numpy as np

from . import model as gm
from .rigid_body import RigidBody, pack

NR = 13   # number of tracked outputs


class Weights:
    """Output weights of the MPC cost (square roots of the quadratic weights)."""

    def __init__(self, Wp=10.0, Wv=3.0, Ww=0.3, Wy=1.0, Wb=3.0):
        self.Wp, self.Wv, self.Ww, self.Wy, self.Wb = Wp, Wv, Ww, Wy, Wb


class BilinearKoopmanPredictor:
    """GE-BKCD bilinear model restricted to its 40-dim closed core (Proposition 18).

    Core layout: [1, R (row-major, 9), p (3), w (3), v (3), R_is w_l with s != l (18),
    w_a w_b with a < b (3)].

    Discretisation: RK4 on dz/dt = A(u) z with A(u) = L_c + T M_T,c + sum tau_i M_tau_i,c.
    Ad is the 4th-order Taylor polynomial of exp(dt A) (exact RK4 transition for a linear ODE)
    and Bd the exact derivative of the RK4 step with respect to u.
    """

    name = 'bmpc'

    def __init__(self, m, J, g, dt, weights):
        mdl = gm.build_model(m, J, g)
        core = gm.CORE
        self.model = mdl
        self.core = core
        self.dt = dt
        self.Lc = mdl.Lf[np.ix_(core, core)]
        self.Mc = [mdl.MT[np.ix_(core, core)]] + [mdl.Mt[i][np.ix_(core, core)] for i in range(3)]
        self.n = len(core)
        assert self.n == 40
        W = weights
        C = np.zeros((NR, 40))
        for k in range(3):
            C[k, 10+k] = W.Wp              # p_k
            C[3+k, 16+k] = W.Wv            # v_k
            C[6+k, 13+k] = W.Ww            # w_k
            C[10+k, 1+3*k+2] = W.Wb        # R_k3
        C[9, 4] = W.Wy                     # R_21
        self.C = C

    def lift(self, state):
        R, p, w, v = state
        return gm.Psi(R, p, w, v)[self.core]

    def step(self, z, u, k=None, state=None):
        Lc, Mc, dt = self.Lc, self.Mc, self.dt
        I = np.eye(40)
        A = Lc + u[0]*Mc[0] + u[1]*Mc[1] + u[2]*Mc[2] + u[3]*Mc[3]
        k1 = A @ z
        y2 = z + dt/2*k1
        k2 = A @ y2
        y3 = z + dt/2*k2
        k3 = A @ y3
        y4 = z + dt*k3
        k4 = A @ y4
        zn = z + dt/6*(k1 + 2*k2 + 2*k3 + k4)
        hA = dt*A
        Ad = I + hA @ (I + hA @ (I/2 + hA @ (I/6 + hA/24)))
        Bd = np.zeros((40, 4))
        for j in range(4):
            M = Mc[j]
            d1 = M @ z
            d2 = M @ y2 + dt/2*(A @ d1)
            d3 = M @ y3 + dt/2*(A @ d2)
            d4 = M @ y4 + dt*(A @ d3)
            Bd[:, j] = dt/6*(d1 + 2*d2 + 2*d3 + d4)
        return zn, Ad, Bd

    def output(self, z):
        return self.C @ z, self.C

    # convenience for analysis scripts
    @staticmethod
    def position(z):
        return z[10:13]

    @staticmethod
    def rotation(z):
        return z[1:10].reshape(3, 3)


class RigidBodyPredictor:
    """Exact 18-state rigid-body model with analytic RK4 sensitivities (NMPC)."""

    name = 'nmpc'

    def __init__(self, m, J, g, dt, weights):
        self.body = RigidBody(m, J, g)
        self.dt = dt
        self.n = 18
        W = weights
        C = np.zeros((NR, 18))
        for k in range(3):
            C[k, 9+k] = W.Wp
            C[3+k, 15+k] = W.Wv
            C[6+k, 12+k] = W.Ww
            C[10+k, 6+k] = W.Wb            # R_k3 (column-major vec)
        C[9, 1] = W.Wy                     # R_21
        self.C = C

    def lift(self, state):
        return pack(*state)

    def step(self, x, u, k=None, state=None):
        return self.body.rk4_sens(x, u, self.dt)

    def output(self, x):
        return self.C @ x, self.C
