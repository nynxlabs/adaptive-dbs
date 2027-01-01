"""Parameters of the Kuramoto beta population of Mirkhani et al. (2025), J Neurosci 45:e2269242025.

All 39 fitted parameter sets are printed in Extended Data Figure 6-2 (a table): 13 rats, three
optimizer runs each. Choices marked "ours" are listed in README.md.

Units (ours): omega0, gamma and K in rad/s, sigma in rad/s^0.5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

N_OSC = 200          # Methods, "Model fitting"
DT_S = 0.0005        # Methods, "Full Kuramoto model": Euler-Maruyama, 0.5 ms


@dataclass(frozen=True)
class Params:
    """One parameter set. No defaults: every set is a printed fit, or says where it comes from."""

    omega0: float
    gamma: float
    K: float
    sigma: float
    n: int = N_OSC
    dt: float = DT_S
    noise: str = "wiener"    # ours: "wiener" (sigma sqrt(dt) per step) | "per_step_dt" (sigma dt)

    def __post_init__(self):
        if self.noise not in ("wiener", "per_step_dt"):
            raise ValueError("noise: wiener | per_step_dt")
        if self.gamma < 0 or self.sigma < 0 or self.n < 1 or self.dt <= 0:
            raise ValueError("gamma and sigma must be >= 0, n >= 1, dt > 0")

    def with_(self, **kw) -> Params:
        return replace(self, **kw)

    @property
    def step_sd(self) -> float:
        """SD of the phase noise added per step (rad)."""
        return self.sigma * (self.dt**0.5 if self.noise == "wiener" else self.dt)

    @property
    def D(self) -> float:
        """Noise intensity of Eq. 2, <xi xi> = 2 D delta: the phase variance grows by 2 D per second."""
        return self.step_sd**2 / (2.0 * self.dt)

    @property
    def K_critical(self) -> float:
        """Coupling at which the asynchronous state of the infinite network loses stability,
        2 (gamma + D) for Cauchy frequencies (our derivation: the first Fourier mode of the phase
        density decays at gamma + D - K/2). K_critical - K equals the printed Deviation column on every row."""
        return 2.0 * (self.gamma + self.D)

    @property
    def cycle_s(self) -> float:
        """One beta cycle at the centre frequency (ours: of the simulated network)."""
        return 2.0 * math.pi / self.omega0


@dataclass(frozen=True)
class Fit:
    """One row of Extended Data Figure 6-2. `error` is the printed f (Eq. 8); `deviation` is the
    printed Deviation, which equals K_critical - K."""

    subject: str
    K: float
    gamma: float
    sigma: float
    omega0: float
    error: float
    deviation: float

    def params(self, **kw) -> Params:
        return Params(omega0=self.omega0, gamma=self.gamma, K=self.K, sigma=self.sigma, **kw)


# Extended Data Figure 6-2: subject, K, gamma, sigma, omega0, f, Deviation, as printed
FITS: tuple[Fit, ...] = tuple(Fit(*r) for r in (
    ("mc031", 5.6228, 9.1736, 3.7082, 224.387, 0.0331, 26.47515),
    ("mc031", 5.0726, 9.9664, 3.1844, 223.9469, 0.0357, 25.0006),
    ("mc031", 5.1193, 9.4422, 3.5884, 222.7461, 0.0356, 26.64171),
    ("mc032", 5.7694, 0.2256, 5.786, 225.6911, 0.0351, 28.1596),
    ("mc032", 9.4375, 6.4934, 4.8966, 225.204, 0.0345, 27.52599),
    ("mc032", 4.286, 0.6135, 5.639, 225.5072, 0.0378, 28.73932),
    ("mc041", 4.8273, 10, 3.4075, 223.4505, 0.0274, 26.78376),
    ("mc041", 2.6199, 9.6109, 3.1597, 221.3587, 0.0251, 26.5856),
    ("mc041", 0.7454, 9.998, 2.6151, 222.1537, 0.0267, 26.08935),
    ("mc042", 4.579, 5.0208, 4.7925, 224.1004, 0.0271, 28.43066),
    ("mc042", 5.1173, 0, 5.8324, 222.9416, 0.0284, 28.89959),
    ("mc042", 4.5156, 9.9736, 3.7427, 225.5895, 0.029, 29.4394),
    ("mc043", 5.5455, 9.9726, 3.9521, 218.0733, 0.0341, 30.01879),
    ("mc043", 6.1547, 10, 3.6659, 218.4292, 0.0336, 27.28412),
    ("mc043", 2.6475, 0.8584, 5.5632, 218.2556, 0.0375, 30.01849),
    ("mc047", 6.5101, 1.5361, 5.7613, 215.0154, 0.027, 29.75468),
    ("mc047", 8.0478, 0.2487, 5.8597, 215.3317, 0.0267, 26.78568),
    ("mc047", 9.7847, 10, 4.1124, 215.8416, 0.0296, 27.12713),
    ("mc049", 2.5799, 9.9541, 3.1715, 221.1876, 0.0324, 27.38671),
    ("mc049", 5.2138, 9.3716, 3.9774, 220.747, 0.0345, 29.34911),
    ("mc049", 0.0628, 9.0564, 3.4165, 219.7357, 0.0357, 29.72247),
    ("mc050", 9.5106, 5.4175, 5.2621, 218.5247, 0.0284, 29.0141),
    ("mc050", 0.7945, 6.4858, 3.4479, 217.5699, 0.0285, 24.06511),
    ("mc050", 9.3705, 4.6673, 5.1967, 218.3789, 0.029, 26.96979),
    ("mc055", 0.915, 9.6541, 3.2064, 249.9889, 0.0342, 28.6742),
    ("mc055", 2.4475, 9.2304, 3.6434, 250, 0.0325, 29.28766),
    ("mc055", 0.0054, 6.7924, 3.9697, 249.0729, 0.0349, 29.33792),
    ("mc056", 7.8124, 4.3539, 5.3867, 248.5024, 0.0329, 29.91194),
    ("mc056", 8.3298, 10, 4.1165, 250, 0.0325, 28.61577),
    ("mc056", 2.4395, 8.6916, 4.0708, 250, 0.0349, 31.51511),
    ("mc057", 1.3925, 9.9441, 1.4411, 217.2204, 0.0393, 20.57247),
    ("mc057", 6.2647, 1.148, 5.3233, 219.1022, 0.0431, 24.36882),
    ("mc057", 1.3622, 9.9063, 1.9662, 219.1962, 0.0409, 22.31634),
    ("mc058", 2.3443, 6.0666, 3.564, 217.7543, 0.0431, 22.491),
    ("mc058", 0, 8.0559, 2.4053, 216.5805, 0.0435, 21.89727),
    ("mc058", 0.0006, 9.9595, 0.7317, 217.5308, 0.0439, 20.45372),
    ("mc059", 8.511, 10, 4.4737, 250, 0.0453, 31.50299),
    ("mc059", 1.1251, 5.7165, 4.1351, 249.9951, 0.0454, 27.40695),
    ("mc059", 7.502, 2.6516, 5.4681, 250, 0.0433, 27.70132),
))

# Extended Data Figure 6-2: the printed CV column, one value per rat: population SD / mean of its three Deviations
PRINTED_CV = {
    "mc031": 0.028323,
    "mc032": 0.017607,
    "mc041": 0.011027,
    "mc042": 0.01425,
    "mc043": 0.044287,
    "mc047": 0.047562,
    "mc049": 0.035549,
    "mc050": 0.0761,
    "mc055": 0.010369,
    "mc056": 0.03951,
    "mc057": 0.069207,
    "mc058": 0.039581,
    "mc059": 0.064612,
}

SUBJECTS = tuple(PRINTED_CV)


def best_fits() -> tuple[Fit, ...]:
    """The fit with the smallest printed error for each rat (ours: how we read "best fit")."""
    return tuple(min((f for f in FITS if f.subject == s), key=lambda f: f.error) for s in SUBJECTS)
