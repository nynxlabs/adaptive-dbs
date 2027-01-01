"""The van Albada plant's JAX backend with the inner loop of Grado et al. (2018) closed around it: every
lane has its own phase, threshold, amplitude and noise stream.

Same settings (ADCConfig) as adapters/grado2018.py, which stays the default and the reference. The plant
(vanalbada2009/jaxfield.py) and the inner loop (grado2018/inner_jax.py) run in one compiled loop.
adapters/grado2018_parity.py checks the two against the reference. The sweep, the baselines and the
optimizer trials aren't here; those run on NumPy. Optional: `uv sync --group gpu`.
"""
from __future__ import annotations

from collections.abc import Sequence

import plants.jax_setup  # noqa: F401  first: sets XLA flags before jax loads

import numpy as np

from adapters.grado2018 import ADCConfig
from controllers.parkinsons.grado2018 import inner_jax
from controllers.parkinsons.grado2018.inner import power_db
from plants.parkinsons.vanalbada2009 import IDX
from plants.parkinsons.vanalbada2009.jaxfield import BGTCSJax

_GPI = IDX["p1"]


def lane_seeds(key: Sequence[int], n: int, start: int = 0) -> np.ndarray:
    """Seeds of lanes start .. start + n - 1 of the stream ``key``. Lane i's seed doesn't depend on n."""
    return (np.random.SeedSequence(list(key)).generate_state(start + n, np.uint64)[start:] >> np.uint64(1)).astype(np.int64)


class SplitRng:
    """Several NumPy generators side by side, each feeding its own block of lanes, so blocks run in one
    batch see what separate runs of BGTCS would."""

    def __init__(self, parts: Sequence[tuple[np.random.Generator, int]]):
        self.parts = list(parts)

    def standard_normal(self, shape: tuple[int, int]) -> np.ndarray:
        m, n = shape
        if n != sum(k for _, k in self.parts):
            raise ValueError(f"{n} lanes asked of blocks {[k for _, k in self.parts]}")
        return np.concatenate([g.standard_normal((m, k)) for g, k in self.parts], axis=1)


# the control function (jaxfield.Control); module level, so it compiles once
def _adc(state, V, k):
    return inner_jax.phase_power_step(state, V[_GPI])


class ClosedLoop:
    """Plant and inner loop together: grado2018.make() and run_block() for the JAX backend."""

    def __init__(self, cfg: ADCConfig, n: int, *, seeds=None, rng=None, dtype: str = "float64", platform: str | None = None):
        self.cfg, self.n = cfg, int(n)
        self.plant = BGTCSJax(cfg.plant_params(), n=n, dt=cfg.dt, noise_sd=cfg.noise_sd, method=cfg.method,
                              seeds=seeds if cfg.noise_sd else None, rng=rng if cfg.noise_sd else None,
                              dtype=dtype, platform=platform)
        self.state = inner_jax.init(self.plant.lfp(), cfg.freq_hz, 1.0 / cfg.dt, cfg.mv_per_ma, tau_slow_s=cfg.tau_slow_s,
                                    tau_fast_ratio=cfg.tau_fast_ratio, dc_tau_s=cfg.dc_tau_s)

    def run(self, steps: int, record: tuple[str, ...] = (), **kw) -> dict[str, np.ndarray]:
        out = self.plant.run(steps, record=record, control=_adc, control_state=self.state, **kw)
        self.state = self.plant.control_state
        return out

    def set(self, theta: np.ndarray) -> None:
        """Hold parameters theta (n, 3), in grado2018.PARAMS order, from the next step on."""
        self.state = inner_jax.set_parameters(self.state, *np.asarray(theta, float).T)

    def run_block(self, theta: np.ndarray, settle_steps: int, measure_steps: int) -> np.ndarray:
        self.set(theta)
        if settle_steps:
            self.run(settle_steps)
        self.set(theta)                         # zeroes the power sum
        self.run(measure_steps)
        return power_db(np.asarray(self.state["acc"]) / measure_steps)

    @property
    def pulses(self) -> np.ndarray:
        """Pulses delivered so far, per lane."""
        return np.asarray(self.state["pulses"])
