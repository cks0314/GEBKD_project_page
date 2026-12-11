"""Small SO(3) helpers shared by the model, the controllers and the scripts."""
import numpy as np


def hat(w):
    """Skew-symmetric matrix [w]_x such that hat(w) @ a = w x a."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rot_from_quat(q):
    """Rotation matrix of the (not necessarily normalised) quaternion q = (a, b, c, d), scalar first."""
    q = q / np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def random_rotation(rng):
    """Uniformly distributed rotation (normalised Gaussian quaternion)."""
    return rot_from_quat(rng.normal(size=4))
