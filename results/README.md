# Results

Outputs of the scripts. Everything here can be regenerated (see the main README).

| File | Written by | Contents |
|---|---|---|
| `table4.csv` | `run_simulation.py` | Table IV: reference envelope and RMS error (cm) of NMPC and BMPC |
| `runs/<path>_<controller>.pkl` | `run_simulation.py` | full closed-loop log of one run (below) |
| `timing.pkl` | `timing.py` | per-step solve times (ms), keyed by (controller, iterations) |

Each `runs/*.pkl` is a dict:

| key | shape / type | meaning |
|---|---|---|
| `tr` | (n, 3) | position after each control step (m) |
| `Rs` | (n, 3, 3) | attitude after each control step |
| `ts` | (n,) | time (s) |
| `er` | (n,) | position error to the reference (m) |
| `w`, `tilt`, `speed` | (n,) | body-rate norm (rad/s), tilt (deg), speed (m/s) |
| `U` | (n, 4) | applied input [T, τ₁, τ₂, τ₃] |
| `rms` | float | RMS error (cm) after the first second, `inf` if diverged |
| `div`, `tdiv` | bool, float | diverged, and when (s) |
| `T`, `Tend`, `dtp` | float | loop period, simulated time, control step |

The `tr`, `er`, `w`, `tilt` and `speed` arrays are identical, bit for bit, to the runs behind the paper.
Load a run with:

```python
import pickle; o = pickle.load(open('results/runs/Satellite_Orbit_bmpc.pkl', 'rb'))
```
