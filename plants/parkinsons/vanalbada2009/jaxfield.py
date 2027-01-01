"""JAX integrator (backend "jax"): the same BGTCS equations, parameters, delays and 1 ms step as the
NumPy reference (model.BGTCS), written to run many lanes with their own settings at once.

What is shared with the reference: the parameters (params.py), the fixed point every lane starts from
(fixed_point.py) and the exact filter map (model._zoh). Only the time loop and the batching are new.
What a batch adds: ``params`` may be one Params per lane (connection strengths, thresholds, maximum
rates, sigma, filter rates, brainstem drive); the delays and ``dt`` must be common. Lane i then runs
as BGTCS(params[i], n=1) would, whatever runs beside it.

Differences in layout, not in the equations: each population keeps only as much rate history as its
longest outgoing delay needs, and the delayed inputs are summed connection by connection instead of
through a matrix product, so float64 results agree to rounding, not bit for bit.

``run()`` compiles the time loop (``lax.scan``) in chunks and keeps the state between calls;
``step()`` has the reference's signature and is only meant for checks: one step per call is slow.
float64 by default; what each precision has been checked for is in PARITY.md.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import partial
from typing import Any

from plants.jax_setup import chunk_lengths, device_for, float_dtype  # first: sets XLA flags

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from .fixed_point import fixed_point, potentials  # noqa: E402
from .model import _zoh  # noqa: E402
from .params import CONNECTIONS, IDX, POPS, Params  # noqa: E402

_E, _S, _Z = IDX["e"], IDX["s"], IDX["z"]

# control(state, V, k) -> (state, dv): a pure JAX function called before step k (counted from t = 0)
# with the potentials V (9, lanes) at its start, in params.POPS order. dv (lanes,), in mV, is added to
# the STN potential after the step, as BGTCS.step(stim_dv) does.
Control = Callable[[Any, Any, Any], tuple[Any, Any]]


def _delay_steps(p: Params, dt: float) -> tuple[tuple[int, int, int], ...]:
    """(target, source, delay in steps) per connection, shortest delay first; the reference's check."""
    out = []
    for a, b in CONNECTIONS:
        steps = p.tau[a + b] / dt
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError(f"delay tau_{a + b} = {p.tau[a + b]} s is not a multiple of dt = {dt}")
        out.append((IDX[a], IDX[b], int(round(steps))))
    return tuple(sorted(out, key=lambda c: c[2]))


def _shared(a: np.ndarray) -> np.ndarray:
    """(..., lanes) -> (..., 1) when every lane has the same value: less memory traffic per step."""
    return a[..., :1] if (a == a[..., :1]).all() else a


def _constants(ps: Sequence[Params], conns, dt: float, phi_n: np.ndarray, noise_sd: float) -> dict[str, np.ndarray]:
    names = [POPS[a] + POPS[b] for a, b, _ in conns]
    Ad, Bd = zip(*(_zoh(-p.alpha, -p.beta, dt) for p in ps))
    Aw, Bw = zip(*(_zoh(-p.gamma_e, -p.gamma_e, dt) for p in ps))
    c = {
        "nu": np.array([[p.nu[k] for p in ps] for k in names]),
        "nu_sn": np.array([p.nu["sn"] for p in ps]),
        "qmax": np.array([[p.qmax[a] for p in ps] for a in POPS]),
        "theta": np.array([[p.theta[a] for p in ps] for a in POPS]),
        "sigma": np.array([p.sigma for p in ps]),
        "Ad": np.stack(Ad, -1), "Bd": np.stack(Bd, -1), "Aw": np.stack(Aw, -1), "Bw": np.stack(Bw, -1),
        "ab": np.array([p.alpha * p.beta for p in ps]), "apb": np.array([p.alpha + p.beta for p in ps]),
        "g": np.array([p.gamma_e for p in ps]), "phi_n": np.asarray(phi_n, float),
    }
    c = {k: _shared(v) for k, v in c.items()}
    return {**c, "dt": np.float64(dt), "noise_sd": np.float64(noise_sd)}


def _rates(c, V, pe):
    """BGTCS.rates(): (S(V) for every population, the same with the cortical wave field for e)."""
    S = c["qmax"] / (1.0 + jnp.exp(-(V - c["theta"]) / c["sigma"]))
    return S, S.at[_E].set(pe)


def bgtcs_step(carry, c, dv, z, *, conns, euler: bool):
    """One step, in the reference's order: rates, history, delayed inputs, noise, filters, stimulus.
    carry = (V, dV (9, lanes), pe, dpe (lanes,), H: one ring buffer per population, k)."""
    V, dV, pe, dpe, H, k = carry
    S, phi = _rates(c, V, pe)
    H = tuple(lax.dynamic_update_index_in_dim(h, phi[b], k % h.shape[0], 0) for b, h in enumerate(H))
    U = [0.0] * len(POPS)
    seen: dict = {}
    for j, (a, b, d) in enumerate(conns):
        if (b, d) not in seen:
            seen[b, d] = phi[b] if d == 0 else lax.dynamic_index_in_dim(H[b], (k - d) % H[b].shape[0], 0, False)
        U[a] = U[a] + c["nu"][j] * seen[b, d]
    drive = c["phi_n"] if z is None else c["phi_n"] + c["noise_sd"] * z
    U[_S] = U[_S] + c["nu_sn"] * drive
    U = jnp.stack(U)
    Qe = S[_E]
    if euler:
        dt, g = c["dt"], c["g"]
        V, dV = V + dt * dV, dV + dt * (c["ab"] * (U - V) - c["apb"] * dV)
        pe, dpe = pe + dt * dpe, dpe + dt * (g * g * (Qe - pe) - 2.0 * g * dpe)
    else:
        A, B = c["Ad"], c["Bd"]
        V, dV = A[0, 0] * V + A[0, 1] * dV + B[0] * U, A[1, 0] * V + A[1, 1] * dV + B[1] * U
        A, B = c["Aw"], c["Bw"]
        pe, dpe = A[0, 0] * pe + A[0, 1] * dpe + B[0] * Qe, A[1, 0] * pe + A[1, 1] * dpe + B[1] * Qe
    if dv is not None:
        V = V.at[_Z].add(dv)
    return V, dV, pe, dpe, H, k + 1


@partial(jax.jit, static_argnames=("n_rec", "every", "conns", "euler", "control", "record", "what"))
def _run_chunk(carry, cstate, c, held, xs, keys, *, n_rec, every, conns, euler, control, record, what):
    """n_rec * every steps; the recorded populations are read after every ``every``-th one."""
    lanes = carry[2].shape[0]
    dtype = carry[2].dtype

    def one(cr, x):
        carry, cs = cr
        k = carry[5]
        z = x.get("z")
        if keys is not None:
            z = jax.vmap(lambda key: jax.random.normal(jax.random.fold_in(key, k), (), dtype))(keys)
        dv = x.get("dv", held)
        if control is not None:
            cs, u = control(cs, carry[0], k)
            u = jnp.broadcast_to(u, (lanes,)).astype(dtype)
            dv = u if dv is None else dv + u
        return (bgtcs_step(carry, c, dv, z, conns=conns, euler=euler), cs), None

    def rec(cr, x):
        cr, _ = lax.scan(one, cr, x, length=every)
        if not record:
            return cr, None
        V, pe = cr[0][0], cr[0][2]
        src = V if what == "V" else _rates(c, V, pe)[1]
        return cr, src[jnp.array(record)]

    xs = jax.tree.map(lambda a: a.reshape((n_rec, every) + a.shape[1:]), xs)
    (carry, cstate), out = lax.scan(rec, (carry, cstate), xs, length=n_rec)
    return carry, cstate, out


class BGTCSJax:
    """Batched JAX twin of model.BGTCS. ``params``: one Params for every lane, or a sequence of ``n``.

    Brainstem noise, one of:

    - ``rng``: a NumPy generator, as the reference takes. Each step uses the next standard_normal(n)
      of it, so the batch gets the numbers BGTCS(n=n, rng=<same generator>) gets.
    - ``seeds``: one integer per lane. The noise is drawn on the device from the lane's own stream:
      the same distribution, other numbers, and a lane's noise doesn't depend on the batch.

    ``noise_sd=0`` needs neither.
    """

    def __init__(self, params: Params | Sequence[Params], n: int | None = None, dt: float = 1e-3,
                 noise_sd: float = 2.0, rng: Any = None, seeds: Sequence[int] | None = None, phi_n=None,
                 method: str = "exact", *, dtype: str = "float64", platform: str | None = None):
        if method not in ("exact", "euler"):
            raise ValueError(f"unknown method {method!r}")
        one = isinstance(params, Params)
        ps = [params] if one else list(params)
        self.n = int(n if n is not None else len(ps))
        if not ps or self.n < 1 or (not one and len(ps) != self.n):
            raise ValueError(f"{len(ps)} Params for {self.n} lanes")
        if noise_sd and (rng is None) == (seeds is None):
            raise ValueError("noise needs either rng (NumPy, as the reference) or seeds (one per lane)")
        if seeds is not None and len(seeds) != self.n:
            raise ValueError(f"{len(seeds)} seeds for {self.n} lanes")
        self.params, self.dt, self.method, self.noise_sd = params if one else tuple(ps), float(dt), method, float(noise_sd)
        self.dtype, self.device = float_dtype(dtype), device_for(platform)
        self._conns = _delay_steps(ps[0], self.dt)
        if any(p.tau != ps[0].tau for p in ps[1:]):
            raise ValueError("every lane needs the same delays")
        phi = np.array([p.phi_n for p in ps]) if phi_n is None else np.asarray(phi_n, float)
        m = self.n if phi.size > 1 else len(ps)       # one row of constants when all lanes are alike
        ps, phi = ps * m if one else ps, np.broadcast_to(phi, (m,))
        c = _constants(ps, self._conns, self.dt, phi, self.noise_sd)
        self._c = jax.device_put({k: v.astype(self.dtype) for k, v in c.items()}, self.device)
        self._rng = rng if noise_sd else None
        self._keys = None
        if noise_sd and seeds is not None:
            s = jax.device_put(np.asarray(seeds, np.int64), self.device)
            self._keys = jax.vmap(jax.random.PRNGKey)(s)
        # initial state per distinct setting (the fixed-point search is slow, so it's cached)
        P, cache = len(POPS), {}
        r0, v0 = np.empty((P, m)), np.empty((P, m))
        for i in range(m):
            key = json.dumps(asdict(ps[i]), sort_keys=True), float(phi[i])
            if key not in cache:
                r = fixed_point(ps[i], float(phi[i]))
                v = potentials(ps[i], r, float(phi[i]))
                cache[key] = [r[a] for a in POPS], [v[a] for a in POPS]
            r0[:, i], v0[:, i] = cache[key]
        self._r0, self._v0 = r0.astype(self.dtype), v0.astype(self.dtype)
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        """Back to the low fixed point and t = 0. Device noise starts over; a NumPy rng goes on."""
        full = lambda a: np.broadcast_to(a, (self.n,))
        depth = [1 + max((d for _, b, d in self._conns if b == j), default=0) for j in range(len(POPS))]
        H = tuple(np.broadcast_to(self._r0[j], (L, self.n)) for j, L in enumerate(depth))
        zeros = np.zeros((len(POPS), self.n), self.dtype)
        self._carry = jax.device_put((np.broadcast_to(self._v0, zeros.shape), zeros, full(self._r0[_E]), zeros[0], H,
                                      np.int64(0)), self.device)
        self.t = 0
        self.control_state: Any = None

    V = property(lambda self: np.asarray(self._carry[0]), doc="Potentials (9, n), mV.")
    dV = property(lambda self: np.asarray(self._carry[1]))
    pe = property(lambda self: np.asarray(self._carry[2]), doc="Cortical wave field phi_e, s^-1.")
    dpe = property(lambda self: np.asarray(self._carry[3]))

    def rates(self) -> np.ndarray:
        """Current firing-rate fields phi (9, n), as BGTCS.rates()."""
        return np.asarray(_rates(self._c, self._carry[0], self._carry[2])[1])

    def lfp(self) -> np.ndarray:
        """GPi voltage (mV) per lane, as BGTCS.lfp()."""
        return self.V[IDX["p1"]].copy()

    # ------------------------------------------------------------ time
    def step(self, stim_dv=None) -> None:
        """The reference's step()."""
        self.run(1, record=(), stim_dv=stim_dv)

    def run(self, steps: int, record: tuple[str, ...] = ("p1",), what: str = "V", stim_dv=None, *,
            control: Control | None = None, control_state: Any = None, record_every: int = 1,
            chunk_steps: int | None = None) -> dict[str, np.ndarray]:
        """Run ``steps`` steps; return {pop: (steps // record_every, n)} of V (mV) or rates (s^-1), read
        after every ``record_every``-th step.

        - ``stim_dv`` (mV on the STN potential after each step): None, a scalar or (n,), held for every
          step as in the reference, or (steps, n).
        - ``control``: closed loop (see Control), added to ``stim_dv``. ``control_state`` is its first
          state; the last one is kept in ``self.control_state``. Reuse one function object between
          calls and put its numbers in the state: a new function recompiles.
        - ``chunk_steps``: compiled chunk length; NumPy noise is drawn and copied over chunk by chunk.
        """
        if what not in ("V", "rates"):
            raise ValueError(f"what must be 'V' or 'rates', not {what!r}")
        every = record_every if record else steps   # nothing to read back: one inner loop per chunk
        dv = None if stim_dv is None else np.asarray(stim_dv, self.dtype)
        per_step = dv is not None and dv.ndim == 2
        if per_step and dv.shape != (steps, self.n):
            raise ValueError(f"stim_dv has shape {dv.shape}, not {(steps, self.n)}")
        held = None if dv is None or per_step else jax.device_put(np.broadcast_to(dv, (self.n,)), self.device)
        chunk = chunk_steps or (1000 if self._rng is not None or per_step else 10_000)
        lengths = chunk_lengths(steps, chunk, record_every)
        self.control_state = control_state
        cs = jax.device_put(control_state, self.device)
        idx, outs, done = tuple(IDX[a] for a in record), [], 0
        for m in lengths:
            xs = {}
            if self._rng is not None:
                xs["z"] = np.asarray(self._rng.standard_normal((m, self.n)), self.dtype)
            if per_step:
                xs["dv"] = dv[done:done + m]
            e = every if record else m
            self._carry, cs, out = _run_chunk(
                self._carry, cs, self._c, held, jax.device_put(xs, self.device), self._keys, n_rec=m // e, every=e,
                conns=self._conns, euler=self.method == "euler", control=control, record=idx, what=what)
            if record:
                outs.append(np.asarray(out))
            done += m
        self.control_state = cs
        self.t += steps
        if not record:
            return {}
        x = np.concatenate(outs)
        return {a: x[:, j] for j, a in enumerate(record)}
