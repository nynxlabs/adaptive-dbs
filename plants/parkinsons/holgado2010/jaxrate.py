"""JAX integrator (backend "jax"): the same two delay equations, parameters and fixed-step RK4 as
the NumPy reference (model.STNGPeRate), written to run many lanes with their own settings at once.

What is shared with the reference: the parameters (params.py), the delay-to-step conversion and
its checks (model._steps) and the initial history (model.fixed_point). Only the integrator and the
batching are new. What a batch adds: ``params`` may be one Params per lane (couplings, gains, time
constants, delays, sigmoids, striatal sign, delay handling, history); only ``dt`` must be common.
Lane i then runs as STNGPeRate(params[i], lanes=1) would, whatever runs beside it.

``run()`` compiles the time loop (``lax.scan``) in chunks and keeps the state between calls;
``step()`` has the reference's signature and is only meant for checks: one step per call is slow.
float64 by default; float32 passed the multi-seed check too (PARITY.md).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from plants.jax_setup import Control, chunk_lengths, device_for, float_dtype  # first: sets XLA flags

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from .model import _stages, _steps, fixed_point  # noqa: E402
from .params import Params  # noqa: E402

_FLOATS = ("c11", "c12", "c21", "c22", "g1", "g2", "tau1", "tau2", "M1", "B1", "M2", "B2", "u2_sign")
_DELAYS = ("d11", "d12", "d21", "d22")

# drive(t_ms) -> (p, u2): cortical and striatal input at time t (a float64 scalar), each a scalar
# or (lanes,); a pure JAX function, evaluated at every step's start, midpoint and end.
Drive = Callable[[Any], tuple[Any, Any]]


def sigmoid(x, M, B):
    """The reference's sigmoid (model.sigmoid), with its arithmetic. float32 overflows at exp(88), hence the
    narrower clip there: S is within 1e-30 of its limit at either."""
    lim = 700.0 if x.dtype == jnp.float64 else 80.0
    e = jnp.exp(jnp.clip(-4.0 * x / M, -lim, lim))
    return M * B / (B + e * (M - B))


def _rhs(c, x1, x2, d, p_in, u1, u2):
    a1 = c["c11"] * d[0] - c["c12"] * d[1] + c["g1"] * (p_in + u1)
    a2 = c["c21"] * d[2] - c["c22"] * d[3] + c["u2_sign"] * c["g2"] * u2
    return ((-x1 + sigmoid(a1, c["M1"], c["B1"])) / c["tau1"],
            (-x2 + sigmoid(a2, c["M2"], c["B2"])) / c["tau2"])


def rate_step(carry, c, u1, p3, v3):
    """One RK4 step. carry = (h1, h2 (L, lanes) ring buffers, x1, x2, k); p3 and v3 are the
    cortical and striatal inputs at the step's start, midpoint and end; u1 is held."""
    h1, h2, x1, x2, k = carry
    L = h1.shape[0]
    dt = c["dt"]
    lane = jnp.arange(h1.shape[1])
    d0, dm, d1 = [], [], []
    for name, h in (("d11", h1), ("d12", h2), ("d21", h1), ("d22", h2)):
        nd = c[name]
        a, b = h[(k - nd) % L, lane], h[(k - nd + 1) % L, lane]
        d0.append(a)
        dm.append(jnp.where(c["linear"], 0.5 * (a + b), a))
        d1.append(jnp.where(c["linear"], b, a))
    k1a, k1b = _rhs(c, x1, x2, d0, p3[0], u1, v3[0])
    k2a, k2b = _rhs(c, x1 + 0.5 * dt * k1a, x2 + 0.5 * dt * k1b, dm, p3[1], u1, v3[1])
    k3a, k3b = _rhs(c, x1 + 0.5 * dt * k2a, x2 + 0.5 * dt * k2b, dm, p3[1], u1, v3[1])
    k4a, k4b = _rhs(c, x1 + dt * k3a, x2 + dt * k3b, d1, p3[2], u1, v3[2])
    x1 = x1 + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    x2 = x2 + dt / 6.0 * (k1b + 2 * k2b + 2 * k3b + k4b)
    k = k + 1
    h1 = lax.dynamic_update_index_in_dim(h1, x1, k % L, 0)
    h2 = lax.dynamic_update_index_in_dim(h2, x2, k % L, 0)
    return h1, h2, x1, x2, k


@partial(jax.jit, static_argnames=("n_rec", "every", "drive", "control", "jax_noise"))
def _run_chunk(carry, cstate, c, held, xs, keys, noise_sd, *, n_rec, every, drive, control, jax_noise):
    """n_rec * every steps; the state is recorded after every ``every``-th one."""
    B = held["u1"].shape[0]
    dtype = held["u1"].dtype

    def one(cr, x):
        carry, cs = cr
        k = carry[4]
        if drive is None:
            p3, v3 = x.get("p", held["p"]), x.get("u2", held["u2"])
        else:
            t = k.astype(jnp.float64) * c["dt64"]
            vals = [drive(t + s * c["dt64"]) for s in (0.0, 0.5, 1.0)]
            p3, v3 = (jnp.stack([jnp.broadcast_to(jnp.asarray(v[i]), (B,)) for v in vals]).astype(dtype)
                      for i in (0, 1))
        if jax_noise:
            z = jax.vmap(lambda key: jax.random.normal(jax.random.fold_in(key, k), (2,), dtype))(keys)
            p3, v3 = p3 + noise_sd[0] * z[:, 0], v3 + noise_sd[1] * z[:, 1]
        elif "z" in x:
            p3, v3 = p3 + noise_sd[0] * x["z"][0], v3 + noise_sd[1] * x["z"][1]
        u1 = x.get("u1", held["u1"])
        if control is not None:
            cs, uc = control(cs, carry[2], carry[3], k)
            u1 = u1 + jnp.broadcast_to(uc, (B,)).astype(dtype)
        return (rate_step(carry, c, u1, p3, v3), cs), u1

    def rec(cr, x):
        cr, u = lax.scan(one, cr, x, length=every)
        return cr, (cr[0][2], cr[0][3], u[-1])

    xs = jax.tree.map(lambda a: a.reshape((n_rec, every) + a.shape[1:]), xs)
    (carry, cstate), out = lax.scan(rec, (carry, cstate), xs, length=n_rec)
    return carry, cstate, out


class STNGPeRateJax:
    """Batched JAX twin of model.STNGPeRate. ``params``: one Params for every lane, or a sequence
    of ``lanes`` Params. ``p0`` and ``u2_0`` (scalars or one per lane) set the "fixed_point" history."""

    def __init__(self, params: Params | Sequence[Params] | None = None, lanes: int | None = None,
                 p0=0.0, u2_0=0.0, *, dtype: str = "float64", platform: str | None = None):
        ps = [params or Params()] * (lanes or 1) if params is None or isinstance(params, Params) else list(params)
        if not ps or (lanes is not None and len(ps) != lanes):
            raise ValueError(f"{len(ps)} Params for {lanes} lanes")
        if len({p.dt for p in ps}) != 1:
            raise ValueError("every lane needs the same dt")
        for p in ps:
            if p.delay_interp not in ("linear", "hold"):
                raise ValueError(f"delay_interp must be 'linear' or 'hold', not {p.delay_interp!r}")
            if p.history not in ("zero", "fixed_point"):
                raise ValueError(f"history must be 'zero' or 'fixed_point', not {p.history!r}")
        self.params, self.lanes, self.dt = tuple(ps), len(ps), ps[0].dt
        self.dtype, self.device = float_dtype(dtype), device_for(platform)
        steps = {k: np.array([_steps(getattr(p, k), p.dt) for p in ps]) for k in _DELAYS}
        self.hist_len = int(max(v.max() for v in steps.values())) + 2
        c = {k: np.array([getattr(p, k) for p in ps], self.dtype) for k in _FLOATS}
        c.update(steps, linear=np.array([p.delay_interp == "linear" for p in ps]),
                 dt=self.dtype.type(self.dt), dt64=np.float64(self.dt))
        self._c = jax.device_put(c, self.device)
        cache: dict[tuple, tuple[float, float]] = {}
        x0 = np.zeros((2, self.lanes))
        p0, u2_0 = (np.broadcast_to(np.asarray(v, float), (self.lanes,)) for v in (p0, u2_0))
        for i, p in enumerate(ps):
            if p.history == "fixed_point":
                key = (p, float(p0[i]), float(u2_0[i]))
                if key not in cache:
                    cache[key] = fixed_point(p, p.g1 * key[1], p.u2_sign * p.g2 * key[2])
                x0[:, i] = cache[key]
        self._x0 = x0.astype(self.dtype)
        self.reset()

    def reset(self) -> None:
        """Back to t = 0 and the initial history."""
        a, b = self._x0
        h = [np.broadcast_to(v, (self.hist_len, self.lanes)) for v in (a, b)]
        self._carry = jax.device_put((h[0], h[1], a, b, np.int64(0)), self.device)
        self.k = 0
        self.control_state = None
        self._streams: tuple | None = None  # (seeds, one generator per distinct seed, lane -> generator)

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    @property
    def x1(self) -> np.ndarray:
        return np.asarray(self._carry[2])

    @property
    def x2(self) -> np.ndarray:
        return np.asarray(self._carry[3])

    def step(self, u1, p_in, u2) -> tuple[np.ndarray, np.ndarray]:
        """The reference's step(): u1 held; p_in and u2 held, or (3, lanes) at start, midpoint, end."""
        xs = {"p": _stages(p_in, self.lanes)[None], "u2": _stages(u2, self.lanes)[None]}
        self._advance(1, 1, u1=u1, xs=xs)
        return self.x1, self.x2

    def run(self, n_steps: int, u1=0.0, p_in=0.0, u2=0.0, *, drive: Drive | None = None,
            control: Control | None = None, control_state: Any = None, noise_sd: tuple[float, float] | None = None,
            seeds: Sequence[int] | None = None, rng: str = "numpy", record_every: int = 1,
            chunk_steps: int = 2000) -> dict[str, np.ndarray]:
        """Advance n_steps and return {"t_ms" (n_rec,), "x1", "x2", "u1" (n_rec, lanes)}.

        Row r holds the state after step (r + 1) * record_every, and the u1 that step used.

        - ``u1``: a scalar or (lanes,), held for the run, or (n_steps, lanes), held over each step.
        - ``p_in``, ``u2``: held values, scalar or (lanes,); or ``drive(t_ms) -> (p, u2)``.
        - ``control(state, x1, x2, k) -> (state, u1)``: closed loop, added to ``u1``. Called before
          step k (counted from t = 0) with the state at its start. ``control_state`` is its first
          state; the last one is kept in ``self.control_state``.
        - ``noise_sd``: standard deviations of the normal sample added to p and to u2, one each per
          step, held over the step (Scenario 3 of Join et al. 2025 uses (1, 1)). ``seeds`` gives one seed per
          lane; equal seeds share their noise. ``rng`` "numpy" draws standard_normal(2) per step
          from default_rng(seed), as adapters/join2026_panels.py does, so a lane gets the same
          numbers as the reference; "jax" draws on the device: the same distribution, other
          numbers. Both continue across run() calls with the same seeds, and start over on reset().

        Reuse the same ``drive`` and ``control`` function objects between calls: a new one recompiles.
        """
        if drive is not None and (np.any(p_in) or np.any(u2)):
            raise ValueError("give p_in and u2, or drive, not both")
        if rng not in ("numpy", "jax"):
            raise ValueError(f"rng must be 'numpy' or 'jax', not {rng!r}")
        gens, inv, keys = None, None, None
        if noise_sd is not None:
            if seeds is None or len(seeds) != self.lanes:
                raise ValueError("noise needs one seed per lane")
            if rng == "jax":
                keys = jax.device_put(np.asarray(jax.vmap(jax.random.PRNGKey)(np.array([int(s) for s in seeds]))), self.device)
            else:
                key = tuple(int(s) for s in seeds)
                if self._streams is None or self._streams[0] != key:
                    uniq, idx = np.unique(key, return_inverse=True)
                    self._streams = (key, [np.random.default_rng(int(s)) for s in uniq], idx)
                _, gens, inv = self._streams
        u1 = np.asarray(u1, self.dtype)
        self.control_state = control_state
        outs, done = [], 0
        for n in chunk_lengths(n_steps, chunk_steps, record_every):
            xs = {}
            if u1.ndim == 2:
                if u1.shape != (n_steps, self.lanes):
                    raise ValueError(f"u1 has shape {u1.shape}, not {(n_steps, self.lanes)}")
                xs["u1"] = u1[done:done + n]
            if gens is not None:
                z = np.stack([g.standard_normal((n, 2)) for g in gens], axis=-1)
                xs["z"] = z[:, :, inv].astype(self.dtype)
            outs.append(self._advance(n, record_every, u1=0.0 if u1.ndim == 2 else u1, p_in=p_in, u2=u2, xs=xs,
                                      keys=keys, noise_sd=noise_sd, drive=drive, control=control))
            done += n
        x1, x2, u = (np.concatenate(a) for a in zip(*outs))
        t = (self.k - n_steps + record_every * np.arange(1, len(x1) + 1)) * self.dt
        return {"t_ms": t, "x1": x1, "x2": x2, "u1": u}

    def _advance(self, n, every, *, u1=0.0, p_in=0.0, u2=0.0, xs=None, keys=None, noise_sd=None, drive=None,
                 control=None):
        B = self.lanes
        held = {"u1": np.broadcast_to(np.asarray(u1, self.dtype), (B,)),
                "p": _stages(p_in, B).astype(self.dtype), "u2": _stages(u2, B).astype(self.dtype)}
        xs = {k: np.asarray(v, self.dtype) for k, v in (xs or {}).items()}
        sd = np.asarray(noise_sd or (0.0, 0.0), self.dtype)
        held, xs, sd = jax.device_put((held, xs, sd), self.device)
        cs = jax.device_put(self.control_state, self.device)
        self._carry, self.control_state, out = _run_chunk(
            self._carry, cs, self._c, held, xs, keys, sd, n_rec=n // every, every=every, drive=drive,
            control=control, jax_noise=keys is not None)
        self.k += n
        return tuple(np.asarray(a) for a in out)
