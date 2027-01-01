"""SAFE-OPT and its unconstrained twin (Cole et al. 2024, J Neural Eng 21:046054), in ask/tell form.

Written from the paper only. The paper searches one stimulation amplitude V (volts) for the
highest discrimination area DA = DS * V (Eq. 6), where the measured discrimination score DS in
[-1, 1] doubles as the safety signal: DS below 0 is unsafe. Two Gaussian processes are refit after
every sample, one on DS and one on DA. SAFE-OPT (Algorithm 2) only samples where the DS model says
it's safe; plain Bayesian optimization (Algorithm 1) samples anywhere.

``ask()`` gives the next amplitude and ``tell(v, ds)`` reports its score, DS. The search
maximizes, and works out DA itself.

What we took from the paper is built in and cites its equation. What we didn't find has no default
here: it's an argument, so a run has to say what it assumed. That includes the eta, beta and alpha
chosen for SAFE-OPT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

SAFE_BURN_IN_V = (0.0, 0.5, 1.0)     # Algorithm 2 line 1; Section 2.6.1
AMPLITUDE_STEP_V = 0.05              # Section 2.2.1
ETA_PLAIN_BO = 0.4                   # Section 3.4: plain Bayesian optimization in vivo
N_BURN_IN = 3                        # Algorithms 1 and 2, line 1
N_MAX_IN_VIVO = 30                   # Section 2.6.1
N_SAMPLES_IN_SILICO = 15             # Section 2.4: samples per simulated trial
SAFETY_THRESHOLD_DS = 0.0            # Section 2.2.1

_SQRT3 = math.sqrt(3.0)
_LOG_2PI = math.log(2.0 * math.pi)
_BAD_FIT = 1e10


class NoSafeAmplitude(RuntimeError):
    """No amplitude passes Eq. 9. We didn't find what SAFE-OPT does then, so ours stops."""


def amplitude_grid(max_v: float, step_v: float = AMPLITUDE_STEP_V) -> np.ndarray:
    """Amplitudes 0..max_v in volts (Section 2.2.1: 0.05 V steps)."""
    return np.round(np.arange(int(round(max_v / step_v)) + 1) * step_v, 10)


def discrimination_area(ds, v):
    """DA = DS * V, in volts (Eq. 6)."""
    return np.asarray(ds, float) * np.asarray(v, float)


# ---------------------------------------------------------------- Gaussian process (Eq. 1-5)

@dataclass(frozen=True)
class Hyper:
    """GP hyperparameters. ``signal_sd`` and ``noise_sd`` are standard deviations in the units of
    the fitted output; ``length_v`` is Eq. 5's sigma_m, in volts."""
    mean: float
    length_v: float
    signal_sd: float
    noise_sd: float

    def __post_init__(self):
        if not (self.length_v > 0 and self.signal_sd > 0 and self.noise_sd > 0):
            raise ValueError("length_v, signal_sd and noise_sd must be positive")

    def to_vector(self, log_positive: bool = True) -> np.ndarray:
        pos = np.array([self.length_v, self.signal_sd, self.noise_sd])
        return np.r_[self.mean, np.log(pos) if log_positive else pos]

    @classmethod
    def from_vector(cls, theta) -> "Hyper":
        """Inverse of ``to_vector(log_positive=True)``."""
        return cls(float(theta[0]), *(float(p) for p in np.exp(theta[1:])))


def matern3(v1, v2, length_v: float, signal_sd: float) -> np.ndarray:
    """Eq. 4-5: k = sf^2 (1 + sqrt3 r) exp(-sqrt3 r), r = |v1 - v2| / length."""
    r = np.abs(np.subtract.outer(np.asarray(v1, float), np.asarray(v2, float))) / length_v
    return signal_sd ** 2 * (1.0 + _SQRT3 * r) * np.exp(-_SQRT3 * r)


class GP:
    """Posterior of a constant-mean Matern GP given data and hyperparameters."""

    def __init__(self, v, y, hyper: Hyper):
        self.v, self.hyper = np.asarray(v, float), hyper
        resid = np.asarray(y, float) - hyper.mean
        k = matern3(self.v, self.v, hyper.length_v, hyper.signal_sd)
        self._chol = cholesky(k + hyper.noise_sd ** 2 * np.eye(self.v.size), lower=True)
        self._alpha = cho_solve((self._chol, True), resid)
        self.neg_log_likelihood = float(0.5 * resid @ self._alpha + np.log(np.diag(self._chol)).sum()
                                        + 0.5 * self.v.size * _LOG_2PI)

    def predict(self, v, with_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation at ``v``; ``with_noise`` adds the measurement noise."""
        h = self.hyper
        kq = matern3(v, self.v, h.length_v, h.signal_sd)
        w = solve_triangular(self._chol, kq.T, lower=True)
        var = np.maximum(h.signal_sd ** 2 - np.sum(w * w, axis=0), 0.0)
        return h.mean + kq @ self._alpha, np.sqrt(var + (h.noise_sd ** 2 if with_noise else 0.0))


@dataclass(frozen=True)
class HyperPrior:
    """Gaussian prior on each hyperparameter (Section 2.3.3): the mean and variance of the other
    subjects' fitted values. ``log_positive`` says whether length, signal and noise are averaged
    as logs; we didn't find which."""
    mean: np.ndarray
    var: np.ndarray
    log_positive: bool

    @classmethod
    def from_subjects(cls, others: list[Hyper], *, log_positive: bool, ddof: int) -> "HyperPrior":
        """``others`` must leave out the subject being searched. ``ddof``: 0 population variance,
        1 sample variance (we didn't find which)."""
        if len(others) < 2:
            raise ValueError("a hyperprior needs at least two other subjects")
        t = np.array([h.to_vector(log_positive) for h in others])
        var = t.var(axis=0, ddof=ddof)
        if not (var > 0).all():
            raise ValueError("the other subjects share a hyperparameter value (two fits stopped at the same "
                             "bound?), so its prior would have no width")
        return cls(t.mean(axis=0), var, log_positive)

    def penalty(self, hyper: Hyper, alpha: float) -> float:
        """Negative log density (without its constant), the variance multiplied by ``alpha``."""
        if not alpha > 0:
            raise ValueError("alpha must be above 0: it multiplies the prior's variance. For no "
                             "hyperprior, pass none")
        dev = hyper.to_vector(self.log_positive) - self.mean
        return float(0.5 * np.sum(dev ** 2 / (alpha * self.var)))


@dataclass(frozen=True)
class FitSetup:
    """How the likelihood is maximized. We didn't find the starts and bounds in the paper, and with
    three samples they can decide the fit, so they're required."""
    starts: tuple[Hyper, ...]
    lower: Hyper
    upper: Hyper


def fit_hyper(v, y, setup: FitSetup, prior: HyperPrior | None = None,
              alpha: float | None = None) -> Hyper:
    """Hyperparameters of the highest likelihood (Section 2.2.1), weighted by the hyperprior if
    there is one (Section 2.3.3)."""
    if (prior is None) != (alpha is None):
        raise ValueError("give prior and alpha together, or neither")

    def objective(theta):
        hyper = Hyper.from_vector(theta)
        try:
            nll = GP(v, y, hyper).neg_log_likelihood
        except LinAlgError:
            return _BAD_FIT
        return nll + (prior.penalty(hyper, alpha) if prior is not None else 0.0)

    lo, hi = setup.lower.to_vector(), setup.upper.to_vector()
    fits = [minimize(objective, np.clip(s.to_vector(), lo, hi), method="L-BFGS-B",
                     bounds=list(zip(lo, hi))) for s in setup.starts]
    best = min(fits, key=lambda r: r.fun)
    if best.fun >= _BAD_FIT:
        raise LinAlgError("no start gave a usable fit")
    return Hyper.from_vector(np.clip(best.x, lo, hi))


# ---------------------------------------------------------------- acquisition (Eq. 7-9)

def kappa(t: int) -> float:
    """Eq. 8: 2 ln(t^2 pi^2 / 6), t = samples collected so far."""
    if t < 1:
        raise ValueError("t counts collected samples and starts at 1")
    return 2.0 * math.log(t * t * math.pi ** 2 / 6.0)


def ucb(mean_da, sd_da, eta: float, t: int) -> np.ndarray:
    """Eq. 7: mu_DA + sqrt(eta kappa_t) sigma_DA."""
    return np.asarray(mean_da) + math.sqrt(eta * kappa(t)) * np.asarray(sd_da)


def safe_mask(mean_ds, sd_ds, beta: float) -> np.ndarray:
    """Eq. 9: mu_DS - beta sigma_DS > 0."""
    return np.asarray(mean_ds) - beta * np.asarray(sd_ds) > SAFETY_THRESHOLD_DS


# ---------------------------------------------------------------- the search (Algorithms 1 and 2)

@dataclass(frozen=True)
class Choices:
    """What we didn't find, or could read two ways, about the two models. Nothing here has a default.

    sd_with_noise: sigma in Eq. 7 and 9 includes the measurement noise.
    share_hyper: the DA model reuses the DS model's fitted values (one reading of Section 2.2.2),
        instead of fitting its own of the same kinds (the other).
    """
    sd_with_noise: bool
    share_hyper: bool


class SafeOpt:
    """Algorithm 2, or Algorithm 1 when ``beta`` is None.

    Parameters
    ----------
    grid_v : amplitudes the search may pick, in volts.
    eta, beta : exploration weight (Eq. 7) and safety weight (Eq. 9).
    burn_in_v : the first amplitudes: ``SAFE_BURN_IN_V`` for Algorithm 2, ``random_burn_in`` for
        Algorithm 1.
    fit_ds, fit_da : fit setups of the two models (they have different units, so different bounds).
    prior_ds, prior_da, alpha : optional hyperpriors and the weight on their variance. With only one of
        the two, the other model is fitted without a prior.
    """

    def __init__(self, grid_v, *, eta: float, beta: float | None, burn_in_v, choices: Choices,
                 fit_ds: FitSetup, fit_da: FitSetup | None, prior_ds: HyperPrior | None = None,
                 prior_da: HyperPrior | None = None, alpha: float | None = None):
        if eta < 0 or (beta is not None and beta < 0):
            raise ValueError("eta and beta can't be negative")
        if (alpha is None) != (prior_ds is None and prior_da is None):
            raise ValueError("give alpha with the hyperpriors, or neither")
        if choices.share_hyper and (fit_da is not None or prior_da is not None):
            raise ValueError("share_hyper: the DA model has no fit of its own")
        if not choices.share_hyper and fit_da is None:
            raise ValueError("fit_da is needed unless share_hyper is set")
        self.grid_v = np.asarray(grid_v, float)
        self.eta, self.beta, self.choices = eta, beta, choices
        self.burn_in_v = tuple(float(b) for b in burn_in_v)
        if not self.burn_in_v:
            raise ValueError("the search needs burn-in samples")
        self.fit_ds, self.fit_da = fit_ds, fit_da
        self.prior_ds, self.prior_da, self.alpha = prior_ds, prior_da, alpha
        self.v: list[float] = []
        self.ds: list[float] = []
        self.estimates_v: list[float] = []      # X*_n, one per sample after the burn-in
        self.model_ds: GP | None = None
        self.model_da: GP | None = None

    def ask(self) -> float:
        """The next amplitude in volts. Ties go to the lowest amplitude (our choice)."""
        n = len(self.v)
        if n < len(self.burn_in_v):
            return self.burn_in_v[n]
        allowed = np.ones(self.grid_v.size, bool)
        if self.beta is not None:
            allowed = safe_mask(*self.model_ds.predict(self.grid_v, self.choices.sd_with_noise), self.beta)
            if not allowed.any():
                raise NoSafeAmplitude(f"no amplitude passes Eq. 9 after {n} samples")
        h = ucb(*self.model_da.predict(self.grid_v, self.choices.sd_with_noise), self.eta, n)
        return float(self.grid_v[np.argmax(np.where(allowed, h, -np.inf))])

    def tell(self, v: float, ds: float) -> None:
        """Report the score ``ds`` measured at ``v`` volts, and refit both models. A trial stopped for
        an adverse reaction scores -1 (Section 2.1.4): report it, or the search may pick ``v`` again."""
        if not (math.isfinite(v) and math.isfinite(ds)):
            raise ValueError("v and ds must be finite: leave out trials with an undefined score, "
                             "but report one stopped for an adverse reaction as -1")
        self.v.append(float(v))
        self.ds.append(float(ds))
        if len(self.v) < len(self.burn_in_v):
            return
        x, y = np.array(self.v), np.array(self.ds)
        h_ds = fit_hyper(x, y, self.fit_ds, self.prior_ds, self.alpha if self.prior_ds else None)
        self.model_ds = GP(x, y, h_ds)
        da = discrimination_area(y, x)
        h_da = h_ds if self.choices.share_hyper else fit_hyper(
            x, da, self.fit_da, self.prior_da, self.alpha if self.prior_da else None)
        self.model_da = GP(x, da, h_da)
        if len(self.v) > len(self.burn_in_v):
            self.estimates_v.append(self.best_v())

    def best_v(self) -> float:
        """X* = argmax mu_DA over the whole grid (Algorithm 1 line 8, Algorithm 2 line 9)."""
        if self.model_da is None:
            raise ValueError("no model yet: finish the burn-in")
        return float(self.grid_v[np.argmax(self.model_da.predict(self.grid_v, False)[0])])

    @property
    def converged(self) -> bool:
        """The last three estimates are equal (Algorithms 1 and 2; Section 2.6.1)."""
        return len(self.estimates_v) >= 3 and len(set(self.estimates_v[-3:])) == 1


def random_burn_in(rng: np.random.Generator, grid_v) -> tuple[float, ...]:
    """Algorithm 1 line 1: three random amplitudes, drawn here from the grid up to 5 V."""
    grid = np.asarray(grid_v, float)
    return tuple(float(x) for x in rng.choice(grid[grid <= 5.0], size=N_BURN_IN))


def run_search(opt: SafeOpt, measure, *, n_max: int, stop_when_converged: bool) -> SafeOpt:
    """Run ``opt`` on ``measure(v) -> DS``. In vivo: ``n_max=30`` and stop when converged
    (Section 2.6.1). In silico: 15 samples per trial (Section 2.4)."""
    while len(opt.v) < n_max and not (stop_when_converged and opt.converged):
        v = opt.ask()
        opt.tell(v, measure(v))
    return opt
