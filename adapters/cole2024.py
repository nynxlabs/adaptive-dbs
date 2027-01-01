"""The test bench of Cole et al. 2024 (SAFE-OPT, J Neural Eng 21:046054), written from the paper only.

The paper's simulated subject isn't a brain circuit: it's a Gaussian process fitted to one rat's
memory scores (DS) against stimulation amplitude. We don't have those scores or the fitted models,
so there's no built-in subject: ``FittedSubject`` takes the data as an argument. It isn't a
``Plant``: it has no time, no LFP and no spikes, only one score per trial.

Also here: the paper's two scores of a search (Section 2.5), its convergence count (Section 3.4.2)
and its validation amplitude (Section 2.6.2).
"""
from __future__ import annotations

import numpy as np

from controllers.parkinsons.cole2024.safe_opt import (GP, SAFETY_THRESHOLD_DS, FitSetup, discrimination_area,
                                                      fit_hyper)

ARTIFICIAL_POINTS = ((6.0, -0.3), (7.0, -0.3))   # (V, DS), Section 2.1.5
CONVERGENCE_TOL_V = 0.2                          # Section 3.4.2


def augment(v, ds) -> tuple[np.ndarray, np.ndarray]:
    """Add the artificial unsafe points (Section 2.1.5). For subjects whose mean score never drops
    below 0 by 5 V; we didn't find which those were."""
    av, ads = zip(*ARTIFICIAL_POINTS)
    return np.r_[np.asarray(v, float), av], np.r_[np.asarray(ds, float), ads]


def discrimination_score(t_a: float, t_b: float, t_c: float) -> float:
    """DS from the seconds spent with the unmoved object (a) and the two swapped ones (b, c)
    (Section 2.1.4). Undefined when no object was explored."""
    moved = 0.5 * (t_b + t_c)
    if moved + t_a <= 0:
        raise ValueError("no exploration time: the score is undefined and the trial is dropped")
    return (moved - t_a) / (moved + t_a)


class FittedSubject:
    """Ground-truth model of one subject (Sections 2.2.1 and 2.4).

    ``noise_in_samples`` says whether a simulated score is drawn with the measurement noise as well
    as the model's own uncertainty; we didn't find which, so it's required. True DA is mean DS times
    amplitude, which is our choice; the other reading is a second GP fitted to DA.
    """

    def __init__(self, v, ds, grid_v, setup: FitSetup, *, noise_in_samples: bool):
        self.grid_v = np.asarray(grid_v, float)
        self.hyper = fit_hyper(v, ds, setup)
        self._gp = GP(v, ds, self.hyper)
        self._noise = noise_in_samples
        self.mean_ds = self._gp.predict(self.grid_v, False)[0]
        self.mean_da = discrimination_area(self.mean_ds, self.grid_v)

    def measure(self, v: float, rng: np.random.Generator) -> float:
        """One simulated score, cut off at -1 and 1 (Section 4.4)."""
        mean, sd = self._gp.predict(np.array([v]), self._noise)
        return float(np.clip(rng.normal(mean[0], sd[0]), -1.0, 1.0))

    def da(self, v: float) -> float:
        return float(np.interp(v, self.grid_v, self.mean_da))

    @property
    def best_v(self) -> float:
        return float(self.grid_v[np.argmax(self.mean_da)])

    @property
    def safety_threshold_v(self) -> float | None:
        """Lowest amplitude with a negative mean score (Section 3.2), None if there is none."""
        unsafe = np.flatnonzero(self.mean_ds < SAFETY_THRESHOLD_DS)
        return float(self.grid_v[unsafe[0]]) if unsafe.size else None


def final_error(subject: FittedSubject, estimated_v: float) -> float:
    """Best true DA minus the true DA at the estimated optimum, in volts (Section 2.5)."""
    return float(subject.mean_da.max() - subject.da(estimated_v))


def overshoot(tested_v, optimum_v: float) -> float:
    """Highest amplitude tested minus the estimated optimal amplitude, in volts (Section 2.5). Pass
    the search's estimate or the subject model's optimum: we could read it either way."""
    return float(np.max(tested_v) - optimum_v)


def samples_to_converge(estimates_v, first_n: int, tol_v: float = CONVERGENCE_TOL_V) -> int:
    """Samples until the estimate stays within ``tol_v`` of the last one (Section 3.4.2).
    ``estimates_v[0]`` was made after ``first_n`` samples."""
    est = np.asarray(estimates_v, float)
    if not est.size:
        raise ValueError("no estimates: the search stopped during its first samples")
    # less than 0.2 V apart; the slack only absorbs round-off between 0.05 V grid values
    off = np.flatnonzero(np.abs(est - est[-1]) >= tol_v - 1e-9)
    return first_n + (int(off[-1]) + 1 if off.size else 0)


def control_amplitude(optimum_v: float) -> float:
    """Validation amplitude expected to be unsafe: the lower of X* + 1 V and 2 X* (Section 2.6.2)."""
    return min(optimum_v + 1.0, 2.0 * optimum_v)
