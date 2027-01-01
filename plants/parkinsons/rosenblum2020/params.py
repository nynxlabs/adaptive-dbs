"""Constants of Rosenblum 2020 (Chaos 30:093131), read from arXiv 2006.14355v2. Dimensionless, as in the paper."""
from __future__ import annotations

# Bonhoeffer-van der Pol ensemble, Eq. 1 and Section II.A
BVP_N = 1000
BVP_COUPLING = 0.03
BVP_I_MEAN, BVP_I_SD = 0.6, 0.1
BVP_RATE, BVP_DAMP, BVP_OFFSET = 0.1, 0.8, 0.7  # dy/dt = 0.1 (x - 0.8 y + 0.7)

# Roessler ensemble, Eq. 10 and Section III.A
ROSSLER_N = 5000
ROSSLER_COUPLING = 0.1
ROSSLER_OMEGA_MEAN, ROSSLER_OMEGA_SD = 1.0, 0.02
ROSSLER_A, ROSSLER_B, ROSSLER_C = 0.15, 0.4, 8.5  # dy/dt = w x + 0.15 y; dz/dt = 0.4 + z (x - 8.5)

# Our choices: the step of the integrator and the spread of the random start.
BVP_DT = 0.05
ROSSLER_DT = 0.02
BVP_START = ((-2.0, 2.0), (-0.5, 1.5))  # x and y, uniform
ROSSLER_START = ((-5.0, 5.0), (-5.0, 5.0), (0.0, 0.1))  # x, y and z, uniform
