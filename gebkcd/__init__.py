"""Code for "Exact Input Coupling with Bounded Drift Residuals: Koopman Modeling and Control of Quadrotors" (arXiv:2612.28474).

Modules
-------
model        109-dim dictionary, exact generators L_f, M_T, M_tau_i, 40-dim core
rigid_body   exact SE(3) rigid body: plant and analytic RK4 sensitivities
predictors   BMPC (bilinear core) and NMPC (rigid body) prediction models
mpc          shared Gauss-Newton MPC (cost, bounds, solver)
references   the six simulation references
closed_loop  closed-loop simulation
"""
from .model import build_model, Psi, IDX, N, CORE, Q, SIM_MASS, SIM_INERTIA, GRAVITY

__all__ = ['build_model', 'Psi', 'IDX', 'N', 'CORE', 'Q', 'SIM_MASS', 'SIM_INERTIA', 'GRAVITY']

__version__ = '1.0.0'
