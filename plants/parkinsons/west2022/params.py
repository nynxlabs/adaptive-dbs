"""Parameters of the West et al. 2022 cortico-basal ganglia-thalamic neural mass model.

Source: West, Magill, Sharott, Litvak, Farmer & Cagnan (2022), PLOS Comput Biol 18:e1009887 (CC BY
4.0). Every number is from the S1 Appendix "Table of Model Parameters" unless a line says otherwise.

We didn't find two quantities the equations need, in the paper or its supplement, so they have no value
here and the model asks for them: the sigmoid slopes R_i and the noise standard deviation sigma.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

# Populations 1-9 of the paper, 0-based here.
POPULATIONS = ("mp", "sp", "ii", "dp", "str", "gpe", "stn", "gpi", "thal")
# The six sources and the population whose voltage is their output (Eq. S1.8-S1.18).
SOURCES = ("m2", "str", "gpe", "stn", "gpi", "thal")
SOURCE_POP = (3, 4, 5, 6, 7, 8)
# The population a source's long-distance input A^n enters (Eq. S1.4, S1.9-S1.17): M2's is mp.
INPUT_POP = (0, 4, 5, 6, 7, 8)


class Row(NamedTuple):
    """One table row: prior, the "Posterior -log scaling" column, and the "Posterior" column."""

    prior: float
    log_scale: float
    posterior: float

    def log_scaled(self) -> float:
        return self.prior * math.exp(self.log_scale)


# Time constants, ms.
TAU_MS = {
    1: Row(3, -0.48, 2), 2: Row(2, -0.27, 2), 3: Row(12, 0.35, 17), 4: Row(18, -0.19, 15),
    5: Row(8, -0.05, 8), 6: Row(8, 0.49, 13), 7: Row(4, -0.68, 2), 8: Row(8, -0.01, 8),
    9: Row(8, 1.0, 8),
}
# Local synaptic gains H_(target, source), Hz, printed as magnitudes; signs are in Eq. S1.4-S1.17.
H_HZ = {
    (1, 1): Row(400, 0.15, 464.90), (2, 1): Row(800, 0.41, 1207.82), (1, 3): Row(400, 0.07, 431.02),
    (3, 3): Row(400, 0.72, 822.30), (3, 1): Row(400, -0.95, 155.41), (3, 4): Row(400, 0.35, 565.31),
    (2, 2): Row(400, 0.01, 402.60), (1, 2): Row(400, 0.40, 593.93), (4, 3): Row(400, -0.50, 241.61),
    (4, 4): Row(400, 0.51, 667.42), (4, 2): Row(800, -0.92, 318.44), (2, 3): Row(400, 0.46, 632.43),
    (3, 2): Row(400, 0.33, 554.68), (2, 4): Row(400, -0.07, 371.34),
    (5, 5): Row(400, 2.12, 849), (9, 9): Row(400, 1.82, 729),
}
H_SIGN = {k: -1 if k[0] == k[1] or k[1] == 3 else 1 for k in H_HZ}
# Input gains C_i (scalars). We found none for sp: `arrays` gives it the value mp and dp share (ours).
C = {1: Row(1, -0.066, 0.9364), 4: Row(1, -0.066, 0.9364), 5: Row(1, 0.25, 1.288),
     6: Row(1, -0.207, 0.813), 7: Row(1, -0.188, 0.829), 8: Row(1, -0.14, 0.874), 9: Row(1, 0.37, 1.45)}
# Long-distance weights omega_(target source, input source), Hz, signed as printed.
OMEGA_HZ = {
    (2, 1): Row(1600, -0.22, 1284), (4, 1): Row(2000, -0.64, 1055), (6, 1): Row(1000, 0.164, 1178),
    (3, 2): Row(-2000, -0.17, -1687), (5, 2): Row(-1600, 0.87, -3819), (4, 3): Row(-2000, 0.9, -4919),
    (3, 4): Row(2000, -0.7, 993), (5, 4): Row(1600, -0.22, 1284), (6, 5): Row(-1000, 0.54, -1716),
    (1, 6): Row(2000, 0.14, 2301),
}
# Delays D_(target source, input source), ms.
DELAY_MS = {
    (2, 1): Row(3, 0.68, 6), (4, 1): Row(3, -0.03, 3), (6, 1): Row(4, 0.61, 7.5),
    (3, 2): Row(7, -0.44, 5), (5, 2): Row(12, -0.55, 7), (4, 3): Row(1, -0.58, 1),
    (3, 4): Row(3, -0.56, 2), (5, 4): Row(3, 0.39, 4), (6, 5): Row(3, 0.56, 5.5),
    (1, 6): Row(8, 0.65, 15.5),
}
# Rows that keep their posterior under the "log_scaled" option too (our choice).
POSTERIOR_ONLY = {("H", (5, 5)), ("H", (9, 9)), ("tau", 9)}

STEP_MS = 0.005        # S2 Appendix
BURN_IN_S = 3.0        # S2 Appendix: initial states zero, first 3 s removed

# Pathways the paper scales, as (target source, input source).
HD, PS = (4, 1), (4, 3)      # hyperdirect M2 -> STN, pallido-subthalamic GPe -> STN
# Network states: factor on the fitted weight (Fig. 2 caption; "Definition of discrete network states").
STATES = {"fitted": {}, "ps_up": {PS: 1.45}, "ps_down": {PS: 0.30}, "hd_up": {HD: 3.50}, "hd_down": {HD: 0.30}}

BETA1_HZ, BETA2_HZ = (14.0, 21.0), (21.0, 30.0)


def value(table: str, key, row: Row, column: str) -> float:
    """A row's value: its "posterior" (what we use), or "log_scaled", prior * exp(log scaling)."""
    if column == "posterior" or (table, key) in POSTERIOR_ONLY:
        return float(row.posterior)
    if column == "log_scaled":
        return row.log_scaled()
    raise ValueError(f"column is 'posterior' or 'log_scaled', not {column!r}")


class Arrays(NamedTuple):
    """The model's constants as arrays. Seconds and Hz."""

    tau_s: np.ndarray        # (9,)
    local_hz: np.ndarray     # (9, 9) signed, [target, source]
    omega_hz: np.ndarray     # (6, 6) signed, [target, source]
    delay_s: np.ndarray      # (6, 6)
    c: np.ndarray            # (9,) input gains; the sp entry is the shared cortical gain


def arrays(column: str = "posterior", scale: dict[tuple[int, int], float] | None = None) -> Arrays:
    """Constants for the fitted model, with `scale` multiplying long-distance weights by pathway."""
    tau = np.array([value("tau", i, TAU_MS[i], column) for i in range(1, 10)]) / 1000.0
    local = np.zeros((9, 9))
    for (i, j), row in H_HZ.items():
        local[i - 1, j - 1] = H_SIGN[i, j] * value("H", (i, j), row, column)
    omega, delay = np.zeros((6, 6)), np.zeros((6, 6))
    for (n, m), row in OMEGA_HZ.items():
        omega[n - 1, m - 1] = value("omega", (n, m), row, column)
        delay[n - 1, m - 1] = value("delay", (n, m), DELAY_MS[n, m], column) / 1000.0
    for (n, m), k in (scale or {}).items():
        if (n, m) not in OMEGA_HZ:
            raise ValueError(f"no pathway {m} -> {n} in the model")
        omega[n - 1, m - 1] *= float(k)
    c = np.zeros(9)
    for i, row in C.items():
        c[i - 1] = value("C", i, row, column)
    c[1] = c[0]              # sp: ours, the value mp and dp share
    return Arrays(tau, local, omega, delay, c)
