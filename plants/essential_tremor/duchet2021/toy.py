"""Made-up parameters for tests: a stable focus near 5 Hz. They model nobody: never report a result from them.

Built by hand so that the fixed point is exactly (0.5, 0.5): with beta = 4 and both sigmoid inputs at 1, the
Jacobian is [[w_EE - 1, -w_IE], [w_EI, -1]] / nu.
"""
from .params import WCParams

TOY = WCParams(w_EE=1.9, w_IE=1.5, w_EI=1.5, eta_E=0.8, eta_I=0.25, nu_s=0.037, beta=4.0, zeta=0.03)
