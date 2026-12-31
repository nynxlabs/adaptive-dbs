"""JAX integrator (backend "jax"): the same neural field, parameters and forward-Euler step as the
NumPy reference (model.STNGPeField), written to run many lanes with their own settings at once.

The builder is shared: the kernels, delay steps, light gain and initial history of every lane come
from the reference's own functions, so every ``Params`` option works here and means the same.
Only the integrator and the batching are new. What a batch adds: ``params`` may be one Params per
lane (so delays and kernels can differ too); only ``dt`` and ``m`` must be common.

Seeds. ``seed`` as an int is the reference's layout: one generator draws the noise of all lanes, so
lane i equals lane i of STNGPeField(p, lanes=B, seed=seed). ``seed`` as a sequence gives every
lane its own generator: lane i equals STNGPeField(params[i], lanes=1, seed=seed[i]), whatever runs
beside it, and equal seeds share their noise. ``rng="numpy"`` (default) draws those same numbers on
the host; ``rng="jax"`` draws on the device, faster in big batches: the same distribution, other
numbers, so it can only be held to the reference statistically (PARITY.md).

``run()`` compiles the time loop (``lax.scan``) in chunks and keeps the state between calls;
``step()`` has the reference's signature and is only meant for checks: one step per call is slow.
Arrays are (lanes, nodes) outside and lanes-last on the device. float64 by default; float32 passed the
multi-seed check too (PARITY.md).
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

from plants.jax_setup import Control, chunk_lengths, device_for, float_dtype  # first: sets XLA flags

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from .model import STNGPeField  # noqa: E402
from .params import Params  # noqa: E402

_LANE = ("K12", "K21", "K22", "tau1", "tau2", "m1", "b1", "m2", "b2")
_UNIT_K = dict(K12=1.0, K21=1.0, K22=1.0)


def sigmoid(x, m, b):
    """The reference's sigmoid (model.sigmoid), with its arithmetic. float32 overflows at exp(88), hence the
    narrower clip there: S is within 1e-30 of its limit at either."""
    lim = 700.0 if x.dtype == jnp.float64 else 80.0
    e = jnp.exp(jnp.clip(-4.0 * x / m, -lim, lim))
    return m * b / (b + (m - b) * e)


def _drive(w, d, h, k):
    """sum_j w_ij h_j(t - d_ij) for every lane: w and d (n_post, n_pre, lanes or 1), h (H, n_pre, lanes)."""
    H, n, B = h.shape
    j = jnp.arange(n)[None, :, None]
    if d.shape[2] == 1:  # one geometry: whole rows of lanes are read at once
        past = h[(k - d[:, :, 0]) % H, j[:, :, 0]]
    else:
        past = h[(k - d) % H, j, jnp.arange(B)[None, None, :]]
    return (w * past).sum(1)


def field_step(carry, c, i1, i2, u):
    """One Euler step. carry = (h1, h2 (H, n, lanes) ring buffers, k); i1, i2, u are (n, lanes)."""
    h1, h2, k = carry
    H = h1.shape[0]
    z1, z2 = h1[k % H], h2[k % H]
    x1 = c["K12"] * _drive(c["w12"], c["d12"], h2, k) + i1 + c["alpha"] * u
    x2 = c["K21"] * _drive(c["w21"], c["d21"], h1, k) + c["K22"] * _drive(c["w22"], c["d22"], h2, k) + i2
    n1 = z1 + (c["dt"] / c["tau1"]) * (-z1 + sigmoid(x1, c["m1"], c["b1"]))
    n2 = z2 + (c["dt"] / c["tau2"]) * (-z2 + sigmoid(x2, c["m2"], c["b2"]))
    k = k + 1
    return (lax.dynamic_update_index_in_dim(h1, n1, k % H, 0),
            lax.dynamic_update_index_in_dim(h2, n2, k % H, 0), k)


@partial(jax.jit, static_argnames=("n_rec", "every", "control", "record"))
def _run_chunk(carry, cstate, c, u_held, xs, keys, *, n_rec, every, control, record):
    """n_rec * every steps; the state is recorded after every ``every``-th one."""
    H, n, B = carry[0].shape
    dtype = carry[0].dtype

    def one(cr, x):
        carry, cs = cr
        k = carry[2]
        i1, i2 = c["mean1"], c["mean2"]
        if keys is not None:
            z = jax.vmap(lambda key: jax.random.normal(jax.random.fold_in(key, k), (2, n), dtype),
                         out_axes=-1)(keys)
            i1, i2 = i1 + c["sd1"] * z[0], i2 - c["sd2"] * z[1]
        elif "z" in x:
            i1, i2 = i1 + c["sd1"] * x["z"][0].T, i2 - c["sd2"] * x["z"][1].T
        u = x["u"].T if "u" in x else u_held
        if control is not None:
            cs, uc = control(cs, carry[0][k % H].T, carry[1][k % H].T, k)
            u = u + jnp.broadcast_to(uc, (B, n)).T.astype(dtype)
        return (field_step(carry, c, i1, i2, u), cs), u

    def rec(cr, x):
        cr, u = lax.scan(one, cr, x, length=every)
        (h1, h2, k), _ = cr
        out = (h1[k % H], h2[k % H], jnp.broadcast_to(u[-1], (n, B)))
        return cr, tuple(a.mean(0) for a in out) if record == "mean" else tuple(a.T for a in out)

    xs = jax.tree.map(lambda a: a.reshape((n_rec, every) + a.shape[1:]), xs)
    (carry, cstate), out = lax.scan(rec, (carry, cstate), xs, length=n_rec)
    return carry, cstate, out


class STNGPeFieldJax:
    """Batched JAX twin of model.STNGPeField. ``params``: one Params for every lane, or a sequence
    of ``lanes`` Params (then ``seed`` must be a sequence too). ``K`` and ``alpha`` as in the reference."""

    def __init__(self, params: Params | Sequence[Params] | None = None, lanes: int | None = None,
                 seed: int | Sequence[int] = 0, K: dict[str, np.ndarray] | None = None,
                 alpha: np.ndarray | None = None, *, rng: str = "numpy", dtype: str = "float64",
                 platform: str | None = None):
        if rng not in ("numpy", "jax"):
            raise ValueError(f"rng must be 'numpy' or 'jax', not {rng!r}")
        one_seed = np.ndim(seed) == 0
        single = params is None or isinstance(params, Params)
        if single:
            ps = [params or Params()] * (lanes or (1 if one_seed else len(seed)))
        else:
            ps = list(params)
            if one_seed:
                raise ValueError("per-lane Params need one seed per lane (repeat a seed to share its noise)")
        B = len(ps)
        if B == 0 or (lanes is not None and B != lanes) or (not one_seed and len(seed) != B):
            raise ValueError(f"{B} Params, lanes={lanes}, seed={seed!r}: the counts differ")
        if len({(p.dt, p.m) for p in ps}) != 1:
            raise ValueError("every lane needs the same dt and m")
        self.params, self.lanes, self.dt, self.n = tuple(ps), B, ps[0].dt, ps[0].m // 6
        self.rng, self.dtype, self.device = rng, float_dtype(dtype), device_for(platform)
        self.seed = int(seed) if one_seed else tuple(int(s) for s in seed)
        # one reference object per distinct geometry (couplings K enter separately)
        geo: dict[Params, int] = {}
        which = np.array([geo.setdefault(p.with_(**_UNIT_K), len(geo)) for p in ps])
        refs = [STNGPeField(p) for p in geo]
        self._H = max(r.H for r in refs)

        def per_lane(arrays):  # (n, n, lanes), or (n, n, 1) when one geometry serves every lane
            return np.stack(arrays, -1) if len(refs) == 1 else np.stack(arrays, -1)[..., which]

        K = K or {}
        c = {k: np.broadcast_to(np.asarray(K.get(k, [getattr(p, k) for p in ps]), float), (B,)) for k in _LANE}
        c.update({k: per_lane([r._w[k] for r in refs]) for k in ("w12", "w21", "w22")})
        self.alpha = np.broadcast_to(np.stack([r.alpha[0] for r in refs])[which] if alpha is None
                                     else np.asarray(alpha, float), (B, self.n))
        c["alpha"] = self.alpha.T
        c["mean1"], c["mean2"], c["sd1"], c["sd2"] = np.array([_input_stats(p) for p in ps]).T
        c["dt"] = np.float64(self.dt)
        c = {k: np.asarray(v, self.dtype) for k, v in c.items()}
        c.update({k: per_lane([r.d[k] for r in refs]).astype(np.int64) for k in ("d12", "d21", "d22")})
        self._c = jax.device_put(c, self.device)
        self._noisy = bool(np.any(np.array([p.noise for p in ps])))
        self.reset()

    def reset(self, seed: int | Sequence[int] | None = None) -> None:
        """Back to t = 0, the initial history and the start of the noise (of ``seed``, if given)."""
        if seed is not None:
            if np.ndim(seed) != np.ndim(self.seed) or (np.ndim(seed) and len(seed) != self.lanes):
                raise ValueError("reset(seed) needs the same form of seed as before")
            self.seed = int(seed) if np.ndim(seed) == 0 else tuple(int(s) for s in seed)
        B, n, H = self.lanes, self.n, self._H
        h1, h2 = np.zeros((H, B, n)), np.zeros((H, B, n))
        if isinstance(self.seed, int):
            ref = STNGPeField(self.params[0], lanes=B, seed=self.seed)
            self._gens, self._lane_gen = [ref.rng], None
            _copy_history(ref, h1, h2, slice(None))
        else:
            # one stream per distinct (seed, geometry): the initial history may draw from it
            keys: dict[tuple, int] = {}
            self._gens, first = [], []
            lane_gen = np.empty(B, int)
            for i, (p, s) in enumerate(zip(self.params, self.seed)):
                key = (p.with_(**_UNIT_K) if p.init != "zero" else None, s)
                if key not in keys:
                    keys[key] = len(keys)
                    if p.init == "zero":  # nothing drawn, nothing to copy
                        self._gens.append(None if self.rng == "jax" else np.random.default_rng(s))
                        first.append(None)
                    else:
                        ref = STNGPeField(p, lanes=1, seed=s)
                        self._gens.append(ref.rng)
                        first.append(ref)
                lane_gen[i] = keys[key]
                if first[keys[key]] is not None:
                    _copy_history(first[keys[key]], h1, h2, slice(i, i + 1))
            self._lane_gen = lane_gen
        self._keys = None
        if self.rng == "jax" and self._noisy:
            if isinstance(self.seed, int):
                base = jax.random.PRNGKey(self.seed)
                keys_ = jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.arange(B))
            else:
                keys_ = jax.vmap(jax.random.PRNGKey)(np.array(self.seed))
            self._keys = jax.device_put(np.asarray(keys_), self.device)
        self._carry = jax.device_put((h1.transpose(0, 2, 1).astype(self.dtype),
                                      h2.transpose(0, 2, 1).astype(self.dtype), np.int64(0)), self.device)
        self.steps = 0
        self.control_state = None

    @property
    def t_ms(self) -> float:
        return self.steps * self.dt

    @property
    def z1(self) -> np.ndarray:
        return np.asarray(self._carry[0][self.steps % self._H]).T

    @property
    def z2(self) -> np.ndarray:
        return np.asarray(self._carry[1][self.steps % self._H]).T

    def step(self, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The reference's step(): u is (lanes, n), (lanes, 1) or None."""
        self.run(1, u)
        return self.z1, self.z2

    def run(self, n_steps: int, u=None, *, control: Control | None = None, control_state: Any = None,
            record: str = "mean", record_every: int = 1, chunk_steps: int = 1000) -> dict[str, np.ndarray]:
        """Advance n_steps and return {"t_ms" (n_rec,), "z1", "z2", "u"}.

        Row r holds the state after step (r + 1) * record_every, and the u that step used: the
        spatial means, (n_rec, lanes), or with ``record="nodes"`` every node, (n_rec, lanes, n).

        - ``u``: None, a held (lanes, n) or (lanes, 1), or (n_steps, lanes, n or 1), held over each
          step. It enters S1 as alpha(r) * u, as in the reference.
        - ``control(state, z1, z2, k) -> (state, u)``: closed loop, added to ``u``. Called before
          step k (counted from t = 0) with the state at its start, z1 and z2 as (lanes, n); u is
          (lanes, n) or (lanes, 1). ``control_state`` is its first state; the last one is kept in
          ``self.control_state``. Reuse the function object between calls: a new one recompiles.
        """
        if record not in ("mean", "nodes"):
            raise ValueError(f"record must be 'mean' or 'nodes', not {record!r}")
        B, n = self.lanes, self.n
        u = np.zeros((B, 1)) if u is None else np.asarray(u, float)
        per_step = u.ndim == 3
        if per_step and len(u) != n_steps:
            raise ValueError(f"u has {len(u)} steps, not {n_steps}")
        held = np.zeros((B, n)) if per_step else np.broadcast_to(u, (B, n))
        held = jax.device_put(held.T.astype(self.dtype), self.device)
        cstate = jax.device_put(control_state, self.device)
        outs, done = [], 0
        for m in chunk_lengths(n_steps, chunk_steps, record_every):
            xs = {}
            if per_step:
                xs["u"] = np.broadcast_to(u[done:done + m], (m, B, n)).astype(self.dtype)
            if self._noisy and self._keys is None:
                xs["z"] = self._draw(m).astype(self.dtype)
            self._carry, cstate, out = _run_chunk(
                self._carry, cstate, self._c, held, jax.device_put(xs, self.device), self._keys,
                n_rec=m // record_every, every=record_every, control=control, record=record)
            outs.append(tuple(np.asarray(a) for a in out))
            done += m
            self.steps += m
        self.control_state = cstate
        z1, z2, uu = (np.concatenate(a) for a in zip(*outs))
        t = (self.steps - n_steps + record_every * np.arange(1, len(z1) + 1)) * self.dt
        return {"t_ms": t, "z1": z1, "z2": z2, "u": uu}

    def _draw(self, m: int) -> np.ndarray:
        """The reference's normal draws for m steps, (m, 2, lanes, n): cortex, then striatum."""
        if self._lane_gen is None:
            return self._gens[0].standard_normal((m, 2, self.lanes, self.n))
        z = np.stack([g.standard_normal((m, 2, self.n)) for g in self._gens], axis=2)
        return z[:, :, self._lane_gen]


def _input_stats(p: Params) -> tuple[float, float, float, float]:
    """Means of the cortical and striatal terms and the scale of their noise (STNGPeField.inputs):
    i1 = mean1 + sd1 N, i2 = mean2 - sd2 N."""
    mean1, mean2 = p.w_cortex * p.cortex_mean, -p.w_striatum * p.striatum_mean
    if not p.noise:
        return mean1, mean2, 0.0, 0.0
    if p.noise_std_abs is not None:
        return mean1, mean2, p.noise_std_abs, p.noise_std_abs
    var = p.input_variance / (p.dt / 1000.0) if p.noise_units == "second" else p.input_variance
    return mean1, mean2, p.w_cortex * np.sqrt(var), p.w_striatum * np.sqrt(var)


def _copy_history(ref: STNGPeField, h1: np.ndarray, h2: np.ndarray, lanes: slice) -> None:
    """Copy a fresh reference's history by lag: its ring may be shorter than ours, and lags past
    its own longest delay are never read."""
    H = len(h1)
    for lag in range(ref.H):
        h1[-lag % H, lanes] = ref.h1[-lag % ref.H]
        h2[-lag % H, lanes] = ref.h2[-lag % ref.H]
