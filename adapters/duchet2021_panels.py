"""Duchet et al. 2021 (isostable against Hilbert amplitude for tremor stimulation): panels.

`printed` simulates nothing: it checks our discount factor (Eq. 5) against what the text and Fig. 4's caption say about
it. `isostable_stimulation` shows how the pieces fit for any parameter set. `field_checks` and `experiment` are the
panel entries of `adapters/duchet2021_experiment.py`, which runs the paper's comparisons on the three patient fits of its
reference 32.
"""
from __future__ import annotations

import os

import numpy as np

from adapters import duchet2021_experiment
from adapters.amplitude_fields import (
    Focus,
    augmented_response,
    euler_scale,
    isostable_amplitude_quick,
    response_field,
    same_coverage,
)
from adapters.duchet2021_experiment import field_checks
from controllers.essential_tremor.duchet2021.phase_space import PhaseSpaceStim, discount
from plants.essential_tremor.duchet2021 import WCParams, drift, fixed_point, jacobian
from plants.essential_tremor.duchet2021.params import DISCOUNTS, MAX_STIM_HZ, QUICK_ISOSTABLE


def experiment(config: dict, seed: int) -> dict:
    """`duchet2021_experiment.experiment`. The variable PAWTRACE_THREADS, if set, replaces the config's thread count.

    How many threads a run gets depends on the machine and changes no result (`test_thread_count_changes_nothing`), so
    it can differ from the config without changing it.
    """
    threads = int(os.environ.get("PAWTRACE_THREADS") or config["threads"])
    return duchet2021_experiment.experiment({**config, "threads": threads}, seed)


def isostable_stimulation(params: WCParams, first: np.ndarray, second: np.ndarray, *, amplitude: float, b: float,
                          periods: float, dt_s: float, control_dt_s: float, coverage: np.ndarray | None = None) -> PhaseSpaceStim:
    """Algorithm 2 on the quick isostable field of `params`, over the bin centres `first` x `second`.

    `periods` and `dt_s` as in Table B. `coverage` is a Hilbert response field whose empty bins are emptied here too.
    """
    x = fixed_point(params)
    focus = Focus.from_jacobian(x, jacobian(params, x))

    def flow(y):
        return drift(params, y)

    grid = np.stack(np.meshgrid(first, second, indexing="ij"), -1)
    gamma0 = response_field(isostable_amplitude_quick(flow, grid, focus, periods, dt_s), first, amplitude)
    if coverage is not None:
        gamma0 = same_coverage(gamma0, coverage)
    gamma = augmented_response(flow, first, second, gamma0, focus.period_s, control_dt_s)
    return PhaseSpaceStim(gamma, first, second, amplitude=amplitude, b=b, centre=float(x[0]), dt_s=control_dt_s)


def printed(config: dict, seed: int) -> dict:
    """Eq. 5 at the paper's four values of b, seen from several points of a cycle, against its description.

    Also reports, without a gate, how much Euler's method should inflate each quick isostable field at Table B's
    settings, for a slowly decaying focus at half the 10 Hz limit ("roughly twice the tremor frequency").
    """
    bs = sorted(float(b) for b in config["b"])
    grid = np.linspace(0.0, 1.0, int(config["points"]))
    start_error = end_error = 0.0
    ordered = falling = True
    for now in config["now"]:
        s = np.concatenate([[now], grid[grid > now]])
        a = np.array([discount(s, now, 1.0, b) for b in bs])
        start_error = max(start_error, float(np.abs(a[:, 0] - 1.0).max()))
        end_error = max(end_error, float(np.abs(a[:, -1]).max()))
        ordered &= bool(np.all(np.diff(a[:, 1:-1], axis=0) < 0))
        falling &= bool(np.all(np.diff(a, axis=1) < 0))
    f = {"start_error": start_error, "end_error": end_error, "larger_b_discounts_more": float(ordered),
         "falls_with_time": float(falling)}
    omega = 2.0 * np.pi * MAX_STIM_HZ / 2.0
    f |= {f"euler_scale_patient{p}": euler_scale(0.0, omega, n, dt) for p, (n, dt) in QUICK_ISOSTABLE.items()}
    s = np.linspace(config["now"][0], 1.0, 200)
    curves = {f"alpha_b{b:g}": {"x": s.tolist(), "y": discount(s, config["now"][0], 1.0, b).tolist(), "kind": "curve"}
              for b in bs}
    return curves | {"features": {"x": list(f), "y": list(f.values()), "kind": "table"}}


__all__ = ["DISCOUNTS", "experiment", "field_checks", "isostable_stimulation", "printed"]
