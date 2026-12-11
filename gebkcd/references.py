"""The six simulation references of the paper (Table IV, Figs. 3-4).

Each reference is a closed curve p(a), a in [0, 2 pi), flown once per loop period T at a
constant phase rate: p_ref(t) = p(2 pi t / T). Velocity and acceleration are obtained by
central differences (h = 1e-4 s). Paths with T < 10 s are flown for two loops.

    Butterfly           figure-eight-like butterfly curve, T = 9 s
    Random Spline       closed random Fourier curve (harmonics 2-18, seed 2)
    Satellite Orbit     10 turns of a circle wound around a sphere, raised 0.5 m
    Aggressive 3D (I)   random sum of sinusoids (seed 11)
    Aggressive 3D (II)  random sum of sinusoids (seed 23)
    Octahedron          12-edge tour of an octahedron, straight edges, 7th-order rest-to-rest
                        time profile on every edge

Every shape except the butterfly is scaled about its centre by s and flown with period T;
(s, T) were solved for target peak speed and body rate of the flat reference:

    path                target v (m/s), |w| (rad/s)     s        T (s)
    Random Spline       3.1, 2.5                        0.980    35.50
    Satellite Orbit     4.0, 3.5                        1.722    21.722
    Aggressive 3D (I)   4.5, 4.0                        1.046    9.98
    Aggressive 3D (II)  4.5, 4.0                        1.213    8.19
    Octahedron          3.0, 5.0                        1.175    14.54

`envelope(name)` returns the peak speed, tilt and body rate of the flat reference.
"""
import math

import numpy as np


# ------------------------------------------------------------------ base shapes
def butterfly(a):
    return np.array([2*math.sin(a)*math.cos(a), math.sin(a), 1.0 + 0.3*math.cos(2*a)])


def satellite(a):
    th = 10*a
    return np.array([0.8*math.sin(a)*math.cos(th), 0.8*math.sin(a)*math.sin(th), 1.2 + 0.7*math.cos(a)])


def _sumsin(seed, amp, harm):
    """Random sum of three sinusoids per axis (harmonics drawn from `harm`)."""
    r = np.random.default_rng(seed)
    C = [[(k, amp[j]*r.uniform(0.4, 1.0)/k**0.5, r.uniform(0, 2*math.pi)) for k in r.choice(harm, 3, replace=False)]
         for j in range(3)]

    def f(a):
        return np.array([(1.5 if j == 2 else 0.0) + sum(A*math.sin(k*a + ph) for k, A, ph in C[j]) for j in range(3)])
    return f


aggr1 = _sumsin(11, (1.6, 1.6, 0.5), np.arange(1, 6))
aggr2 = _sumsin(23, (1.6, 1.6, 0.5), np.arange(1, 6))


def _rand_closed(seed, K=16, k0=2, decay=0.3):
    """Closed random Fourier curve (harmonics k0..K, coefficients ~ N(0,1)/k^decay),
    fitted into a 3.0 x 3.0 x 1.2 m box centred at (0, 0, 1.4)."""
    r = np.random.default_rng(seed)
    ks = np.arange(k0, K+1)
    C = np.array([[r.normal()/k**decay for k in ks] for _ in range(6)])  # sin/cos coefficients x, y, z

    def raw(a):
        s = np.sin(np.outer(np.atleast_1d(a), ks))
        c = np.cos(np.outer(np.atleast_1d(a), ks))
        return np.stack([s @ C[2*j] + c @ C[2*j+1] for j in range(3)], -1)
    Pts = raw(np.linspace(0, 2*np.pi, 6000, endpoint=False))
    lo, hi = Pts.min(0), Pts.max(0)
    box = np.array([3.0, 3.0, 1.2])
    ctr = np.array([0, 0, 1.4])

    def f(a):
        return ctr + (raw(a)[0] - (lo+hi)/2)*box/(hi-lo)
    return f


# Octahedron: vertices, and the 12-edge tour through them
_S, _ZC, _SZ = 1.0, 1.5, 0.7
OCT_VERTICES = np.array([[_S, 0, _ZC], [-_S, 0, _ZC], [0, _S, _ZC], [0, -_S, _ZC], [0, 0, _ZC+_SZ], [0, 0, _ZC-_SZ]])
OCT_TOUR = OCT_VERTICES[[0, 2, 1, 3, 0, 4, 2, 5, 1, 4, 3, 5, 0]]
OCT_EDGE_TIME = 1.2                                   # s per edge (before rescaling)
OCT_PERIOD = (len(OCT_TOUR)-1)*OCT_EDGE_TIME


def _s7(u):
    """0 -> 1 with zero 1st-3rd derivatives at both ends."""
    return 35*u**4 - 84*u**5 + 70*u**6 - 20*u**7


def _octa_straight_t(t):
    n = len(OCT_TOUR) - 1
    T = n*OCT_EDGE_TIME
    t = t % T
    i = min(int(t/OCT_EDGE_TIME), n-1)
    u = (t - i*OCT_EDGE_TIME)/OCT_EDGE_TIME
    return OCT_TOUR[i] + _s7(u)*(OCT_TOUR[i+1] - OCT_TOUR[i])


def octahedron(a):
    return _octa_straight_t(a/(2*math.pi)*OCT_PERIOD)


def _scaled(f, s, dz=0.0):
    """Scale shape f about the centre of its bounding box by s, then shift up by dz."""
    A = np.array([f(a) for a in np.linspace(0, 2*np.pi, 400, endpoint=False)])
    c = (A.max(0) + A.min(0))/2
    return lambda a: c + s*(f(a) - c) + np.array([0, 0, dz])


# ------------------------------------------------------------------ final references
# name: (shape p(a), loop period T in s), in order of increasing aggressiveness
PATHS = {
    'Butterfly':          (butterfly, 9.0),
    'Random Spline':      (_scaled(_rand_closed(2, K=18), 0.980, 0.0), 35.50),
    'Satellite Orbit':    (_scaled(satellite, 1.722, 0.5), 21.722),
    'Aggressive 3D (I)':  (_scaled(aggr1, 1.046, 0.0), 9.98),
    'Aggressive 3D (II)': (_scaled(aggr2, 1.213, 0.0), 8.19),
    'Octahedron':         (_scaled(octahedron, 1.175, 0.0), 14.54),
}


def slug(name):
    """File-name form of a path name, e.g. 'Aggressive 3D (I)' -> 'Aggressive_3D_I'."""
    return name.replace(' ', '_').replace('(', '').replace(')', '')


def ref_fn(name):
    """Return (r, T): r(t) = (p_ref, v_ref, a_ref) and the loop period T."""
    f, T = PATHS[name]
    h = 1e-4

    def P(t):
        return f(2*math.pi*t/T)

    def r(t):
        p = P(t)
        v = (P(t+h) - P(t-h))/(2*h)
        a = (P(t+h) - 2*p + P(t-h))/h**2
        return p, v, a
    return r, T


def run_length(name):
    """Simulated time: two loops if T < 10 s, otherwise one."""
    T = PATHS[name][1]
    return T*(2 if T < 10 else 1)


def flat_attitude(a, g=9.81):
    """Differentially-flat attitude for acceleration a (thrust axis along a + g e3, yaw 0)."""
    f = a + g*np.array([0, 0, 1.])
    zb = f/np.linalg.norm(f)
    yb = np.cross(zb, [1., 0, 0])
    yb /= np.linalg.norm(yb)
    return np.stack([np.cross(yb, zb), yb, zb], 1)


def envelope(name, dt=2e-3, g=9.81):
    """Peak speed, tilt and body rate of the flat reference over one loop."""
    r, T = ref_fn(name)
    t = np.arange(0, T, dt)
    P = np.array([r(x)[0] for x in t])
    V = np.gradient(P, dt, axis=0)
    Acc = np.gradient(V, dt, axis=0)
    f = Acc + [0, 0, g]
    zb = f/np.linalg.norm(f, axis=1, keepdims=True)
    yb = np.cross(zb, [1., 0, 0])
    yb /= np.linalg.norm(yb, axis=1, keepdims=True)
    xb = np.cross(yb, zb)
    R = np.stack([xb, yb, zb], 2)
    Rd = np.gradient(R, dt, axis=0)
    W = np.einsum('tji,tjk->tik', R, Rd)
    w = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)
    k = slice(10, -10)
    tilt = np.degrees(np.arccos(np.clip(zb[:, 2], -1, 1)))
    return dict(T=T, v=np.linalg.norm(V, axis=1)[k].max(), tilt=tilt[k].max(), w=np.linalg.norm(w, axis=1)[k].max(),
                ext=P.max(0)-P.min(0), zmin=P[:, 2].min(), zmax=P[:, 2].max())
