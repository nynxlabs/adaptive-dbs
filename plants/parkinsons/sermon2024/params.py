"""Every constant of the Sermon 2024 model, with where the paper prints it.

Sermon, Wiest, Tan, Denison & Duchet (2024), Neurobiol Dis 199:106565 (CC BY 4.0), PMC11300885 and
its supplement ("S"). No value here was read off a plot.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

POOLS = ("rrp", "rp", "rtp")          # readily releasable, recycling, reserve (§2.2)
DT_S = 1e-4                           # Euler-Maruyama step, and the length of a pulse (§2.5, Eq. 2)


@dataclass(frozen=True)
class Params:
    """The fitted set (Table A) by default."""

    k_mu: float = 11976.0             # coupling strength off stimulation, rad/s (Table A, Eq. 5)
    stim_i: float = 72053.0           # stimulation intensity during a pulse, rad/s (Table A, Eq. 2)
    zeta: float = 5.920               # noise, rad/sqrt(s) (Table A, Eq. 1)
    f: tuple[float, ...] = (-0.780, 0.198, 0.302, 0.851, 0.998)   # coupling function f0..f4 (Table A, Eq. 6)
    omega_hz: float = 249.0           # mean natural frequency; Hz per §3.2 and S B.2 (Table A)
    sigma_hz: float = 26.317          # its standard deviation (Table A)
    m: tuple[float, ...] = (1.0, 0.5, 0.3)          # pool-coupling factors M (Table A)
    tau_s: tuple[float, ...] = (1.0, 10.0, 50.0)    # replenishment time constants (Table A)
    p: tuple[float, ...] = (0.3, 0.02, 0.00035)     # release probability per pulse (Table A)
    n: int = 50                       # oscillators (§2.1)

    def with_(self, **changes) -> "Params":
        c = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in changes.items()}
        return replace(self, **c)


FITTED = Params()
# Table B, the low natural frequency sets of Fig. S.9 and S.10; the rest is Table A.
LOW_OMEGA = FITTED.with_(omega_hz=20.0, sigma_hz=2.11, f=(-0.68, *FITTED.f[1:]))
LOW_OMEGA_RTP = LOW_OMEGA.with_(p=(0.3, 0.02, 0.00007), tau_s=(1.0, 10.0, 10.0))
# S E.2, the two mostly disconnected neurons of a slice: only f0 and N change.
SLICE = FITTED.with_(n=2, f=(-0.110, *FITTED.f[1:]))
SETS = {"fitted": FITTED, "low_omega": LOW_OMEGA, "low_omega_rtp": LOW_OMEGA_RTP, "slice": SLICE}
SLICE_CONSTANT_FACTOR = 130 * DT_S    # 0.013: constant current with the mean of 130 Hz pulses (S E.2)
