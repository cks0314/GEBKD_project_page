# Exact Input Coupling with Bounded Drift Residuals: Koopman Modeling and Control of Quadrotors

Code for the paper

> **Exact Input Coupling with Bounded Drift Residuals: Koopman Modeling and Control of Quadrotors**
> Chandan Kumar Sah, Jishnu Keshavan. Indian Institute of Science, Bengaluru.
> arXiv preprint [arXiv:2612.28474](https://arxiv.org/abs/2612.28474), 2026.

**Paper:** [arXiv:2612.28474](https://arxiv.org/abs/2612.28474) · **Code:** [github.com/cks0314/GEBKD_project_page](https://github.com/cks0314/GEBKD_project_page) · **Project page:** `docs/` (GitHub Pages)

<p align="center"><img src="docs/static/images/model_structure.png" width="760" alt="Structure of the exact bilinear model"></p>

The quadrotor rigid body on SE(3) is lifted into 109 observables Ψ(x). The lift is chosen so that
the thrust and torque act through **constant, exact** matrices:

```
dΨ/dt = ( L_f + M_T T + Σ_i M_τi τ_i ) Ψ + e_f(x)
```

- `M_T` and `M_τi` are exact at every attitude. They are built in closed form from the mass and
  inertia, with no data fitting. `M_T` has 58 nonzeros, all equal to ±1/m or 2/m. Each `M_τi` has 16 nonzeros (48 for a non-diagonal J).
- The drift remainder `e_f` is zero on the physical states (R, p, ω, v) and on the velocity
  products. It is bounded by an explicit polynomial in |ω| and |v| (Proposition 12).
- A 40-dimensional sub-model (the *core*) is closed under all three generators. The bilinear MPC
  (BMPC) predicts with this core.

This repository contains the model and the bilinear MPC, and reproduces the paper's **model checks** and its
**closed-loop simulation results** for BMPC and NMPC.

## Contents

```
gebkcd/                  the model and the controllers (Python package)
  model.py               109-dim dictionary Ψ, generators L_f, M_T, M_τi, 40-dim core
  rigid_body.py          exact SE(3) rigid body: plant and analytic RK4 sensitivities
  predictors.py          BMPC (bilinear core) and NMPC (exact rigid body) prediction models
  mpc.py                 shared Gauss-Newton MPC (cost, bounds, solver)
  references.py          the six simulation references
  closed_loop.py         closed-loop simulation
scripts/                 one script per result (table below)
tests/                   pytest suite (model exactness, Jacobians, references, closed loop)
results/                 outputs of the scripts: Table IV (csv), full closed-loop logs, timing data
docs/                    project page (GitHub Pages)
```

## Installation

```bash
git clone https://github.com/cks0314/GEBKD_project_page.git && cd GEBKD_project_page
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Needs only numpy and scipy. Tested with Python 3.13, numpy 2.5.3 and scipy 1.18.1.

Check the installation:

```bash
python -m pytest            # 33 tests, about 5 s
python scripts/verify_model.py
```

## Reproducing the paper

| Paper | Script | Output | Time* |
|---|---|---|---|
| §IX-A: sparsity counts, ranks 22/25, failure on det R = −1, input channels exact, zero remainder rows, core closure | `scripts/verify_model.py` | console | 1 s |
| Prop. 12: remainder bound, c_q² = 25/8, worst ratio 0.92 | `scripts/remainder_bound.py` | console | 20 s |
| Prop. 17, Table III: model along a planned roll | `scripts/refframe_check.py` | console | 20 s |
| Table IV: peak speed / tilt / body rate of each reference | `scripts/reference_envelopes.py` | console | 2 s |
| Table IV: closed-loop RMS error, NMPC / BMPC | `scripts/run_simulation.py` | `results/table4.csv`, `results/runs/*.pkl` | 2 min (`--jobs 2`: 1 min) |
| Computation time per control step, NMPC vs BMPC | `scripts/timing.py` | `results/timing.pkl` | 1 min |

\*Single core of a recent laptop CPU.

Every script takes `--help`. The saved runs in `results/runs/` hold every logged quantity (positions,
attitudes, errors, inputs), so you can analyse or plot them without rerunning the simulations.

### Table IV (reproduced, `results/table4.csv`)

RMS position error (cm) on the nominal plant. The first second is excluded. Paths with a loop
period under 10 s are flown twice.

| Reference | peak v (m/s) | peak tilt (°) | peak ‖ω‖ (rad/s) | NMPC | **BMPC** |
|---|---:|---:|---:|---:|---:|
| Butterfly | 1.56 | 11 | 0.30 | 0.358 | **0.360** |
| Random Spline | 3.11 | 41 | 2.51 | 0.986 | **1.106** |
| Satellite Orbit | 4.00 | 50 | 3.50 | 1.290 | **1.658** |
| Aggressive 3D (I) | 4.50 | 59 | 3.99 | 1.518 | **1.868** |
| Aggressive 3D (II) | 4.50 | 53 | 4.01 | 1.776 | **2.317** |
| Octahedron | 3.00 | 47 | 5.00 | 1.625 | **2.243** |

The paper's comparison with the KQ-LMPC baseline is not part of this release.

The runs in `results/runs/` are identical, bit for bit, to the runs that produced the paper's
table. `tests/test_closed_loop.py` checks the first 0.4 s of four of them.

## Simulation setup

Both controllers share one solver. Only the prediction model differs.

- **Plant:** exact rigid body. RK4 at 2 ms, with R projected back onto SO(3) every step. Mass 1.3 kg,
  J = diag(0.02, 0.03, 0.04) kg m², nominal parameters (no model mismatch).
- **MPC** (`gebkcd/mpc.py`): horizon H = 12, Δt = 20 ms, 3 Gauss–Newton iterations per step,
  warm-started by shifting.
  - Cost on position, velocity, body rate, R₂₁ (yaw) and the thrust axis Re₃ against its
    differentially-flat reference.
  - Input regularisation towards flat thrust.
  - Bounds: 0 ≤ T ≤ 4mg, |τᵢ| ≤ 1.5 N m.
- **BMPC:** the 40-dimensional core of the exact model, discretised with RK4. The step and its
  input sensitivities are exact.
- **NMPC:** the true 18-state dynamics, RK4 with analytic sensitivities. It is the reference for
  what an exact prediction model can achieve.
- **Start and divergence:** each run starts on the reference with the flat attitude and zero body
  rate. A run counts as diverged when the error exceeds 5 m.

## Using the model

```python
import numpy as np
from gebkcd import build_model, Psi, CORE

mdl = build_model(m=1.3, J=np.diag([0.02, 0.03, 0.04]), g=9.81)
mdl.Lf, mdl.MT, mdl.Mt          # 109 x 109 generators (Mt = [M_tau1, M_tau2, M_tau3])
mdl.reductions                   # the 12 products R_ij R_k3 written in {1, R, q}

R, p, w, v = np.eye(3), np.zeros(3), np.array([0.1, 0, 0]), np.zeros(3)
T, tau = 1.3*9.81, np.zeros(3)
A = mdl.Lf + T*mdl.MT + sum(tau[i]*mdl.Mt[i] for i in range(3))
dpsi = A @ Psi(R, p, w, v)       # exact on every row except C6-C9 and Cq (the remainder rows)
A_core = A[np.ix_(CORE, CORE)]   # 40-dim closed core used by the MPC
```

Closed loop:

```python
from gebkcd.closed_loop import simulate
out = simulate('bmpc', 'Satellite Orbit')     # 'bmpc' | 'nmpc'
print(out['rms'], 'cm')
```

## Notes

- **Timing.** Absolute times depend on the machine, so compare ratios. On our test machine
  (`results/timing.pkl`), NMPC needs 3.6× the BMPC time per step.
- **Table III** uses the hardware vehicle's parameters (m = 0.4838 kg,
  J = diag(0.922, 1.212, 1.113) g m²). Everything else uses the simulation airframe.
- **Hardware experiments.** The flight code (PX4 v1.17 on a Kakute H7 Mini, Raspberry Pi 5 companion,
  Qualisys motion capture) is not part of this release. <!-- TODO: add the hardware stack if it is to be released -->

## Project page

`docs/` is a static site: Bulma and KaTeX from CDNs, with videos and images under `docs/static/`.
To publish it, open **Settings → Pages** and choose *Deploy from a branch*, `main`, folder `/docs`.
The page's "Code" button links to this repository.

## Citation

```bibtex
@article{sah2026exact,
  title={Exact Input Coupling with Bounded Drift Residuals: Koopman Modeling and Control of Quadrotors},
  author={Sah, Chandan Kumar and Keshavan, Jishnu},
  journal={arXiv preprint arXiv:2612.28474},
  year={2026}
}
```

## License

<!-- TODO: choose a license (e.g. MIT or BSD-3-Clause) and add a LICENSE file. -->
No license has been chosen yet. Until one is added, all rights are reserved by the authors.
