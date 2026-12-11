"""GE-BKCD: Generator-Exact Bilinear Koopman Modelling and Control of Quadrotors on SE(3).

Modules
-------
model        109-dim dictionary, exact generators L_f, M_T, M_tau_i, 40-dim core
rigid_body   exact SE(3) rigid body: plant and analytic RK4 sensitivities
predictors   BMPC (bilinear core) and NMPC (rigid body) prediction models
kq_lmpc      KQ-LMPC baseline predictor (needs kq-lmpc-quadrotor==1.1.2)
mpc          shared Gauss-Newton MPC (cost, bounds, solver)
references   the six simulation references
closed_loop  closed-loop simulation
"""
from .model import build_model, Psi, IDX, N, CORE, Q, SIM_MASS, SIM_INERTIA, GRAVITY

__all__ = ['build_model', 'Psi', 'IDX', 'N', 'CORE', 'Q', 'SIM_MASS', 'SIM_INERTIA', 'GRAVITY']

__version__ = '1.0.0'
