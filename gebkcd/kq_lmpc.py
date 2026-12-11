"""KQ-LMPC baseline predictor (Rajkumar et al., arXiv:2409.12374).

Built on the authors' own published package, `pip install kq-lmpc-quadrotor==1.1.2`
(class KoopmanLift with M = 3, N = 2). Their prediction model is the lifted LPV system

    dX/dt = A X + calB(x*) u~,      u~ = [T, tau - w* x J w*],

with calB evaluated along a guide trajectory x*: the measured state at the first step and
the physical state recovered from the predicted lifted state afterwards, as in the authors'
acados formulation. Discretisation: exact RK4 transition Phi0 and input map Phi1 for the
linear part (4th-order Taylor polynomials), so all three controllers use RK4.

The one change to the authors' code: their numpy `fcn_calB` reads R row-major while the
state stores it column-major (their CasADi version, which their MPC uses, is column-major).
`_KQ.fcn_calB` corrects this.

Two equivalent implementations are provided:
  fast=False  the authors' calB and a central-difference output Jacobian. Used for the
              closed-loop results (Table IV).
  fast=True   the same calB formula and an analytic output Jacobian written out in numpy.
              Used for the computation-time comparison so that all three predictors are
              equally optimised Python. `tests/test_kq_lmpc.py` checks the two agree.
"""
import importlib.util
import os

import numpy as np

from .predictors import NR

E3 = np.array([0, 0, 1.])


def _load_authors_module():
    spec = importlib.util.find_spec('kq_lmpc_quadrotor')
    if spec is None:
        raise ImportError('KQ-LMPC baseline needs the authors\' package: '
                          'pip install kq-lmpc-quadrotor==1.1.2')
    path = os.path.join(os.path.dirname(spec.origin), 'QuadrotorKoopman.py')
    s = importlib.util.spec_from_file_location('QuadrotorKoopman', path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


_qk = _load_authors_module()


class _KQ(_qk.KoopmanLift):
    """Authors' KoopmanLift with the rotation in fcn_calB read column-major."""

    def fcn_calB(self, x_act, sc=1):
        x = np.array(x_act, float).reshape(-1)
        xx = x.copy()
        R = x[6:15].reshape(3, 3, order='F')
        xx[6:15] = R.T.reshape(-1, order='F')        # their routine reads row-major: hand it R^T
        Xl = self.fcn_gen_koopman_states_se3(x.reshape(-1, 1))
        orig = self.fcn_gen_koopman_states_se3
        self.fcn_gen_koopman_states_se3 = lambda _x: Xl   # lifting inside calB reads 'F': give it x
        try:
            B = super().fcn_calB(xx, sc)
        finally:
            self.fcn_gen_koopman_states_se3 = orig
        return B


def make_kq(m, J, g=9.81, M=3, N=2):
    params = {'mass': m, 'J': np.asarray(J, float), 'd': 0.1, 'g': g, 'e3': E3.reshape(-1, 1)}
    return _KQ(params, M, N)


def state18(R, p, w, v):
    """State vector of the authors' package: [p, v, vec_F(R), w]."""
    return np.concatenate([p, v, R.reshape(-1, order='F'), w])


def actual(kq, X):
    """Physical (R, p, w, v) from a lifted state (as the authors' fcn_se3_states_to_actual)."""
    M = kq.M
    R = X[9*M:9*M+9].reshape(3, 3, order='F')
    Z = X[9*M+9:9*M+18].reshape(3, 3, order='F')
    W = R.T @ Z
    w = np.array([-W[1, 2], W[0, 2], -W[0, 1]])
    return R, R @ X[0:3], w, R @ X[3*M:3*M+3]


def _skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


class KQLMPCPredictor:
    name = 'kq'

    def __init__(self, m, J, g, dt, weights, fast=False):
        self.m, self.J, self.g, self.dt = m, np.asarray(J, float), g, dt
        self.Ji = np.linalg.inv(self.J)
        self.W = weights
        self.fast = fast
        self.kq = make_kq(m, J, g)
        self.M, self.N = self.kq.M, self.kq.N
        A = self.kq.fcn_A_lifted()
        self.n = A.shape[0]
        I = np.eye(self.n)
        hA = dt*A
        self.Phi0 = I + hA @ (I + hA @ (I/2 + hA @ (I/6 + hA/24)))
        self.Phi1 = dt*(I + hA @ (I/2 + hA @ (I/6 + hA/24)))
        self._SJ = [_skew(self.Ji[:, i]) for i in range(3)]

    # ------------------------------------------------------------------ interface
    def lift(self, state):
        if self.fast:
            return self.lift_np(*state)
        return self.kq.fcn_gen_koopman_states_se3(state18(*state).reshape(-1, 1)).ravel()

    def step(self, X, u, k, state):
        J = self.J
        Rs, ps, ws, vs = state if k == 0 else actual(self.kq, X)
        if self.fast:
            Bd = self.Phi1 @ self.calB_np(Rs, ps, ws, vs)
        else:
            B = self.kq.fcn_calB(state18(Rs, ps, ws, vs))
            Bd = self.Phi1 @ B
        ut = np.concatenate([[u[0]], u[1:] - np.cross(ws, J @ ws)])
        Xn = self.Phi0 @ X + Bd @ ut
        return Xn, self.Phi0, Bd

    def output(self, X):
        if self.fast:
            return self.output_analytic(X)
        return self.y(X), self.dy_numeric(X)

    # ------------------------------------------------------------------ outputs
    def y(self, X):
        R, p, w, v = actual(self.kq, X)
        W = self.W
        return np.concatenate([W.Wp*p, W.Wv*v, W.Ww*w, [W.Wy*R[1, 0]], W.Wb*R[:, 2]])

    def dy_numeric(self, X, h=1e-6):
        Jy = np.zeros((NR, self.n))
        for i in range(self.n):
            d = np.zeros(self.n)
            d[i] = h
            Jy[:, i] = (self.y(X+d) - self.y(X-d))/(2*h)
        return Jy

    def output_analytic(self, X):
        M = self.M
        W = self.W
        R = X[9*M:9*M+9].reshape(3, 3, order='F')
        Z = X[9*M+9:9*M+18].reshape(3, 3, order='F')
        p1 = X[0:3]
        y1 = X[3*M:3*M+3]
        Wm = R.T @ Z
        y = np.concatenate([W.Wp*(R @ p1), W.Wv*(R @ y1), W.Ww*np.array([-Wm[1, 2], Wm[0, 2], -Wm[0, 1]]),
                            [W.Wy*R[1, 0]], W.Wb*R[:, 2]])
        D = np.zeros((NR, self.n))
        iR = 9*M
        iZ = 9*M+9
        for i in range(3):
            D[i, 0:3] = W.Wp*R[i]
            D[3+i, 3*M:3*M+3] = W.Wv*R[i]
            for j in range(3):
                D[i, iR+i+3*j] = W.Wp*p1[j]
                D[3+i, iR+i+3*j] = W.Wv*y1[j]
        # w = (-W12, W02, -W01),  W_ab = sum_c R_ca Z_cb
        for row, (a, b, sg) in zip(range(6, 9), [(1, 2, -1), (0, 2, 1), (0, 1, -1)]):
            for c_ in range(3):
                D[row, iR+c_+3*a] = W.Ww*sg*Z[c_, b]
                D[row, iZ+c_+3*b] = W.Ww*sg*R[c_, a]
        D[9, iR+1] = W.Wy
        for i in range(3):
            D[10+i, iR+i+6] = W.Wb
        return y, D

    # ------------------------------------------------------------------ numpy lift and calB
    def lift_np(self, R, p, w, v):
        M, N, g = self.M, self.N, self.g
        WT = _skew(w).T
        P = [np.eye(3)]
        for _ in range(max(M, N)):
            P.append(P[-1] @ WT)
        Rt = R.T
        ps = [P[i] @ (Rt @ p) for i in range(M)]
        ys = [P[i] @ (Rt @ v) for i in range(M)]
        hs = [-P[i] @ (Rt @ (g*E3)) for i in range(M)]
        zs = [(R @ np.linalg.matrix_power(_skew(w), i)).reshape(-1, order='F') for i in range(N)]
        return np.concatenate(ps + ys + hs + zs)

    def calB_np(self, R, p, w, v):
        M, N, m, g, Ji = self.M, self.N, self.m, self.g, self.Ji
        WT = _skew(w).T
        P = [np.eye(3)]
        for _ in range(max(M, N)+1):
            P.append(P[-1] @ WT)
        Rt = R.T
        p1 = Rt @ p
        y1 = Rt @ v
        h1 = -Rt @ (g*E3)

        def Psi(l, a):
            out = np.zeros((3, 3))
            for i in range(1, l):
                out += P[i-1] @ _skew(P[l-1-i] @ a) @ Ji
            return out

        def G(l):
            cols = []
            for S in self._SJ:
                gk = np.zeros((3, 3))
                for i in range(1, l):
                    gk += P[i-1] @ S @ P[l-1-i]
                cols.append(gk.reshape(-1, order='F'))
            return np.stack(cols, 1)

        B = np.zeros((self.n, 4))
        kR = np.kron(np.eye(3), R)
        for l in range(2, M+1):
            B[3*(l-1):3*l, 1:] = Psi(l, p1)
        B[3*M:3*M+3, 0] = E3/m
        for l in range(M+2, 2*M+1):
            B[3*(l-1):3*l, 0] = P[l-M-1] @ E3/m
            B[3*(l-1):3*l, 1:] = Psi(l-M, y1)
        for l in range(2*M+2, 3*M+1):
            B[3*(l-1):3*l, 1:] = Psi(l-2*M, h1)
        for l in range(3*M+2, 3*M+N+1):
            r0 = 9*M + 9*(l-3*M-1)
            B[r0:r0+9, 1:] = kR @ G(l-3*M)
        return B

    # convenience for analysis scripts
    def position(self, X):
        return actual(self.kq, X)[1]

    def rotation(self, X):
        return actual(self.kq, X)[0]
