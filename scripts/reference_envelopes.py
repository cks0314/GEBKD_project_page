"""Peak speed, tilt and body rate of each simulation reference (first columns of Table IV).

Values are those the reference itself demands by differential flatness (yaw held at zero), so
they are the same for every controller and do not depend on mass or inertia.

    python scripts/reference_envelopes.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from gebkcd.references import PATHS, envelope, run_length   # noqa: E402


def main():
    print(f"{'path':20s} {'T (s)':>7s} {'sim (s)':>8s} {'v (m/s)':>8s} {'tilt (deg)':>10s} {'|w| (rad/s)':>11s}   extent (m)")
    for n in PATHS:
        e = envelope(n)
        ext = ' x '.join(f'{x:.2f}' for x in e['ext'])
        print(f"{n:20s} {e['T']:7.2f} {run_length(n):8.2f} {e['v']:8.2f} {e['tilt']:10.1f} {e['w']:11.2f}   {ext}")


if __name__ == '__main__':
    main()
