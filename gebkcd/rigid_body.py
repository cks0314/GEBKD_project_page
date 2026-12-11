"""Exact quadrotor rigid-body dynamics on SE(3).

Used twice in the simulations:
  * as the plant (`RigidBody.plant_step`: RK4 at 2 ms with SVD re-projection onto SO(3)), and
  * as the NMPC prediction model (`RigidBody.rk4_sens`: one RK4 step of the 18-state ODE
    together with its analytic sensitivities, i.e. no finite differences).

18-state vector for the NMPC: x = [vec(R) (column-major), p, w, v].
Input u = [T, tau_1, tau_2, tau_3].
"""
import numpy as np

from .so3 import hat

I3 = np.eye(3)
E3 = np.array([0, 0, 1.])
# vec_F(hat(w)) = HW @ w   (column-major vec)
HW = np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 0.]])


def pack(R, p, w, v):
    """(R, p, w, v) -> 18-vector, R stored column-major."""
    return np.concatenate([R.ravel(order='F'), p, w, v])


def unpack(x):
    """18-vector -> (R, p, w, v)."""
    R = x[:9].reshape(3, 3, order='F')
    return R, x[9:12], x[12:15], x[15:18]


class RigidBody:
    """Quadrotor with mass m, inertia J and gravity g."""

    def __init__(self, m, J, g=9.81):
        self.m = m
        self.J = np.asarray(J, float)
        self.Ji = np.linalg.inv(self.J)
        self.g = g

    # ------------------------------------------------------------------ continuous time
    def f(self, x, u):
        """Vector field of the 18-state ODE."""
        m, g, J, Ji = self.m, self.g, self.J, self.Ji
        R, p, w, v = unpack(x)
        T = u[0]
        tau = u[1:]
        fR = (R @ hat(w)).ravel(order='F')
        fp = v
        fw = Ji @ (tau - np.cross(w, J @ w))
        fv = (T*(R @ E3) - m*g*E3)/m
        return np.concatenate([fR, fp, fw, fv])

    def jacobians(self, x, u):
        """Analytic A = df/dx (18x18) and B = df/du (18x4)."""
        m, J, Ji = self.m, self.J, self.Ji
        R, p, w, v = unpack(x)
        T = u[0]
        A = np.zeros((18, 18))
        B = np.zeros((18, 4))
        A[0:9, 0:9] = np.kron(hat(w).T, I3)                       # dR/dR
        A[0:9, 12:15] = np.kron(I3, R) @ HW                       # dR/dw
        A[9:12, 15:18] = I3                                       # dp/dv
        A[12:15, 12:15] = -Ji @ (hat(w) @ J - hat(J @ w))         # dw/dw
        A[15:18, 0:9] = (T/m)*np.kron(E3.reshape(1, 3), I3)       # dv/dR
        B[15:18, 0] = (R @ E3)/m                                  # dv/dT
        B[12:15, 1:4] = Ji                                        # dw/dtau
        return A, B

    # ------------------------------------------------------------------ discrete time
    def rk4_sens(self, x, u, dt):
        """One RK4 step and its exact derivatives.

        Returns x_next (no SO(3) re-projection), Ad = dx_next/dx and Bd = dx_next/du.
        """
        f, AB = self.f, self.jacobians
        k1 = f(x, u)
        A1, B1 = AB(x, u)
        x2 = x + dt/2*k1
        A2, B2 = AB(x2, u)
        k2 = f(x2, u)
        x3 = x + dt/2*k2
        A3, B3 = AB(x3, u)
        k3 = f(x3, u)
        x4 = x + dt*k3
        A4, B4 = AB(x4, u)
        k4 = f(x4, u)
        xn = x + dt/6*(k1 + 2*k2 + 2*k3 + k4)
        I = np.eye(18)
        dk1x = A1
        dk1u = B1
        dx2x = I + dt/2*dk1x
        dx2u = dt/2*dk1u
        dk2x = A2 @ dx2x
        dk2u = A2 @ dx2u + B2
        dx3x = I + dt/2*dk2x
        dx3u = dt/2*dk2u
        dk3x = A3 @ dx3x
        dk3u = A3 @ dx3u + B3
        dx4x = I + dt*dk3x
        dx4u = dt*dk3u
        dk4x = A4 @ dx4x
        dk4u = A4 @ dx4u + B4
        Ad = I + dt/6*(dk1x + 2*dk2x + 2*dk3x + dk4x)
        Bd = dt/6*(dk1u + 2*dk2u + 2*dk3u + dk4u)
        return xn, Ad, Bd

    def plant_step(self, R, p, w, v, u, dt, h=0.002):
        """Simulate the true plant over one control interval dt with zero-order-hold input u.

        RK4 with internal step h; R is projected back onto SO(3) (SVD) after every step.
        """
        m, g, J, Ji = self.m, self.g, self.J, self.Ji

        def f(R, p, w, v):
            return R @ hat(w), v, Ji @ (u[1:] - np.cross(w, J @ w)), u[0]*R[:, 2]/m - g*E3

        for _ in range(int(round(dt/h))):
            k1 = f(R, p, w, v)
            k2 = f(R+h/2*k1[0], p+h/2*k1[1], w+h/2*k1[2], v+h/2*k1[3])
            k3 = f(R+h/2*k2[0], p+h/2*k2[1], w+h/2*k2[2], v+h/2*k2[3])
            k4 = f(R+h*k3[0], p+h*k3[1], w+h*k3[2], v+h*k3[3])
            R = R + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            p = p + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            w = w + h/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            v = v + h/6*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
            Uu, _, Vt = np.linalg.svd(R)
            R = Uu @ Vt
        return R, p, w, v
