"""The network of Ortone et al. 2023: `full_model` (section 1.2, "Complete Model") and `two_loop_model` (section 1.4,
"Simplified Model").

One 0.1 ms step, in our order (we found the method and the step in the paper, not the order): inputs due at the start of the step
raise the conductances, every cell takes one 4th-order Runge-Kutta step, cells at or above V_peak fire and are reset, and their
spikes are queued to arrive one delay after the end of the step. Inside the Runge-Kutta stages V counts as at most V_peak, so a
cell on its upstroke can't overflow the exponential or throw w off.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numba as nb
import numpy as np

from . import params as p
from .params import Cell, Link, Readings


@dataclass(frozen=True)
class Population:
    name: str
    size: int
    cell: Cell


@dataclass(frozen=True)
class Layout:
    """Populations and links, before anything is drawn. `recorded` cells of each population feed the spectra."""

    populations: tuple[Population, ...]
    links: tuple[Link, ...]
    scale: int = 1

    @property
    def starts(self) -> dict[str, int]:
        ends = np.cumsum([0] + [q.size for q in self.populations])
        return {q.name: int(at) for q, at in zip(self.populations, ends)}

    @property
    def n_cells(self) -> int:
        return sum(q.size for q in self.populations)

    def index(self, name: str) -> int:
        return [q.name for q in self.populations].index(name)

    def recorded(self, name: str) -> int:
        """Cells behind the spectra: N_p(1), whatever n is (section 1.8)."""
        return self.populations[self.index(name)].size // self.scale


def _scaled(layout: Layout, n: int) -> Layout:
    """Sizes times n, probabilities over n, so the mean number of inputs per cell stays (section 1.8)."""
    if n < 1 or int(n) != n:
        raise ValueError("n is a whole number, 1 or more")
    return Layout(tuple(replace(q, size=q.size * int(n)) for q in layout.populations),
                  tuple(replace(k, probability=k.probability / n) for k in layout.links), int(n))


def full_model(dopamine: float = 1.0, n: int = 1) -> Layout:
    """All six populations. `dopamine` is the paper's D_d: it scales D2's outside rate, higher is more loss (Eq. 3)."""
    cells = dict(p.CELLS)
    cells["D2"] = replace(cells["D2"], nu_ext=dopamine * cells["D2"].nu_ext)
    return _scaled(Layout(tuple(Population(k, p.SIZES[k], cells[k]) for k in p.SIZES), p.LINKS), n)


def two_loop_model(helper_rates_khz: Mapping[str, float], eps: float, dopamine: float = 1.0, n: int = 1) -> Layout:
    """The STN loop and the striatal loop, coupled by `eps` (0 apart, 1 as in the full model).

    `helper_rates_khz` are the outside rates of D2*, GPTI* and STN* at D_d = 1. **We didn't find them in the paper**, so they have
    no default. It says each helper fires at the mean rate of the population it stands in for. README.md has the rates we tried.
    """
    if set(helper_rates_khz) != set(p.HELPERS) or any(v is None or not v >= 0 for v in helper_rates_khz.values()):
        raise ValueError(f"give an outside rate in kHz for each of {sorted(p.HELPERS)}: we didn't find them in the paper")
    if not 0.0 <= eps <= 1.0:
        raise ValueError("eps runs from 0 to 1")
    table = {(k.source, k.target): k for k in p.LINKS}
    half = p.SIZES["GPTI"] // 2
    d2 = replace(p.CELLS["D2"], nu_ext=dopamine * p.CELLS["D2"].nu_ext, I_e=p.LOOP_I_E["D2"])
    populations = [
        Population("D2", p.SIZES["D2"], d2),
        Population("FSN", p.SIZES["FSN"], replace(p.CELLS["FSN"], **p.LOOP_FSN)),
        Population("GPTI-A", half, replace(p.CELLS["GPTI"], I_e=p.LOOP_I_E["GPTI-A"])),
        Population("GPTI-B", half, replace(p.CELLS["GPTI"], I_e=p.LOOP_I_E["GPTI-B"])),
        Population("STN", p.SIZES["STN"], p.CELLS["STN"]),
    ]
    for name, real in p.HELPERS.items():
        rate = helper_rates_khz[name] * (dopamine if name == "D2*" else 1.0)
        populations.append(Population(name, p.SIZES[real] // 2, replace(p.CELLS[real], nu_ext=rate, I_e=p.LOOP_I_E[name])))

    def link(source, target, kind, factor, weight=None):
        base = table[kind]
        return replace(base, source=source, target=target, probability=factor * base.probability,
                       weight=base.weight if weight is None else weight)

    d2_gp, gp_fsn, gp_stn, stn_gp = ("D2", "GPTI"), ("GPTI", "FSN"), ("GPTI", "STN"), ("STN", "GPTI")
    w_gp, w_d2 = p.LOOP_W_GP_FSN, p.LOOP_W_D2_GPTI
    links = [
        # inside a loop
        link("FSN", "D2", ("FSN", "D2"), 1.0, p.LOOP_W_FSN_D2), link("D2", "GPTI-B", d2_gp, 1.0, w_d2),
        link("GPTI-B", "FSN", gp_fsn, 1.0, w_gp), link("GPTI-A", "STN", gp_stn, 1.0), link("STN", "GPTI-A", stn_gp, 1.0),
        # between loops (Eq. 2)
        link("D2", "GPTI-A", d2_gp, eps, w_d2), link("GPTI-A", "FSN", gp_fsn, eps, w_gp),
        link("GPTI-B", "STN", gp_stn, eps), link("STN", "GPTI-B", stn_gp, eps),
        # helpers; D2* and STN* have half the cells, so twice the probability
        link("D2*", "GPTI-A", d2_gp, 2 * (1 - eps), w_d2), link("STN*", "GPTI-B", stn_gp, 2 * (1 - eps)),
        link("GPTI*", "FSN", gp_fsn, 1 - eps, w_gp), link("GPTI*", "STN", gp_stn, 1 - eps),
    ]
    return _scaled(Layout(tuple(populations), tuple(k for k in links if k.probability > 0)), n)


# ---------------------------------------------------------------- drawing the network


@nb.njit(nogil=True, cache=True)
def _draw(rng, n_source, n_target, prob, same, out, indptr):
    """Every (source, target) pair is linked with chance `prob`, by jumping from one linked pair to the next."""
    total, at, k, log_q = n_source * n_target, -1, 0, np.log1p(-prob)
    row = 0
    while True:
        at += 1 + int(np.log(1.0 - rng.random()) / log_q)
        if at >= total:
            break
        s, t = at // n_target, at % n_target
        if same and s == t:
            continue
        if k == out.size:
            return -1
        while row < s:
            row += 1
            indptr[row] = k
        out[k] = t
        k += 1
    while row < n_source:
        row += 1
        indptr[row] = k
    return k


def draw_link(rng: np.random.Generator, n_source: int, n_target: int, prob: float, no_self: bool) -> tuple[np.ndarray, np.ndarray]:
    """`indptr`, `targets` by source cell. A pair is linked at most once."""
    mean = n_source * n_target * prob
    out, indptr = np.empty(int(mean + 10 * np.sqrt(mean) + 100), np.int32), np.zeros(n_source + 1, np.int64)
    k = _draw(rng, n_source, n_target, prob, no_self, out, indptr)
    if k < 0:
        raise RuntimeError("more links than ten standard deviations allow")
    return indptr, out[:k].copy()


# ---------------------------------------------------------------- one step


@nb.njit(nogil=True, inline="always")
def _slope(model, v, w, ge, gi, i, c):
    """dV/dt and dw/dt. `c` holds a population's constants in the order of `_constants`."""
    C, E_L, E_ex, E_in, V_th, a, tau_w, V_peak, k, V_b, DT, g_L = c
    v = min(v, V_peak)
    cur = -ge * (v - E_ex) - gi * (v - E_in) - w + i
    if model == 0:
        cur += -g_L * (v - E_L) + g_L * DT * np.exp((v - V_th) / DT)
    else:
        cur += k * (v - E_L) * (v - V_th)
    if model == 2:
        drive = a * (v - V_b) ** 3 if v < V_b else 0.0
    elif model == 3:
        drive = a * (v - V_b) ** 3 if v > V_b else 0.0
    else:
        drive = a * (v - E_L)
    return cur / C, (drive - w) / tau_w


def _constants(c: Cell) -> tuple[float, ...]:
    return tuple(float(x) for x in (c.C, c.E_L, c.E_ex, c.E_in, c.V_th, c.a, c.tau_w, c.V_peak, c.k, c.V_b, c.DT, c.g_L))


@nb.njit(nogil=True, inline="always")
def _decay(x):
    """What is left of a conductance at stages 2, 3 and 4 and after the step, by the same Runge-Kutta rule (x = h/tau)."""
    second = 1 - 0.5 * x
    third = 1 - 0.5 * x * second
    return second, third, 1 - x * third, 1 - x + x**2 / 2 - x**3 / 6 + x**4 / 24


@nb.njit(nogil=True, inline="always")
def _rk4(v, w, ge, gi, i, model, c, tau_ex, tau_in, h):
    """One step for one cell. The conductances only decay inside a step."""
    e2, e3, e4, e_end = _decay(h / tau_ex)
    j2, j3, j4, j_end = _decay(h / tau_in)
    a1, b1 = _slope(model, v, w, ge, gi, i, c)
    a2, b2 = _slope(model, v + 0.5 * h * a1, w + 0.5 * h * b1, ge * e2, gi * j2, i, c)
    a3, b3 = _slope(model, v + 0.5 * h * a2, w + 0.5 * h * b2, ge * e3, gi * j3, i, c)
    a4, b4 = _slope(model, v + h * a3, w + h * b3, ge * e4, gi * j4, i, c)
    return v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), w + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4), ge * e_end, gi * j_end


@nb.njit(nogil=True, cache=True)
def _run(rng, n_steps, t0, state, start, stop, model, consts, taus, reset, adapt, i_e, w_ext, group_pop, group_first, group_step,
         group_size, group_rate, link_src, link_dst, link_delay, link_weight, link_exc, indptr, targets, ptr_at, tgt_at,
         buf_ex, buf_in, stride, extra, extra_pop, total, recorded):
    """Advance `n_steps`. Counts of spikes go to `total` (all cells) and `recorded` (every `stride`-th), by population and step."""
    v, w, ge, gi = state[0], state[1], state[2], state[3]
    n_pop, slots = start.size, buf_ex.shape[0]
    spikes = np.empty(v.size, np.int32)
    for s in range(n_steps):
        slot = (t0 + s) % slots
        inc_ex, inc_in = buf_ex[slot], buf_in[slot]
        # outside pulses: the sum of independent Poisson trains is one Poisson count shared out at random
        for g in range(group_pop.size):
            for _ in range(rng.poisson(group_rate[g] * group_size[g] * p.DT_MS)):
                cell = group_first[g] + group_step[g] * int(rng.random() * group_size[g])
                inc_ex[cell] += w_ext[cell]
        for q in range(n_pop):
            c, m = consts[q], model[q]
            tuple_c = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11])
            current = i_e[q] + (extra[s] if q == extra_pop else 0.0)
            n_spikes = 0
            for j in range(start[q], stop[q]):
                v[j], w[j], ge[j], gi[j] = _rk4(v[j], w[j], ge[j] + inc_ex[j], gi[j] + inc_in[j], current, m, tuple_c,
                                                taus[q, 0], taus[q, 1], p.DT_MS)
                inc_ex[j] = 0.0
                inc_in[j] = 0.0
                if v[j] >= c[7]:
                    v[j] = reset[q]
                    w[j] += adapt[q]
                    spikes[n_spikes] = j - start[q]
                    n_spikes += 1
                    if (j - start[q]) % stride == 0:
                        recorded[q, s] += 1
            total[q, s] = n_spikes
            for k in range(link_src.size):
                if link_src[k] != q:
                    continue
                into = (buf_ex if link_exc[k] else buf_in)[(t0 + s + 1 + link_delay[k]) % slots]
                first = start[link_dst[k]]
                for u in range(n_spikes):
                    row = ptr_at[k] + spikes[u]
                    for x in range(indptr[row], indptr[row + 1]):
                        into[first + targets[tgt_at[k] + x]] += link_weight[k]


class Network:
    """One drawn network and its state. The same layout, readings and seed give the same run.

    `ext_scale` multiplies a population's outside rate; `motor_scale` that of a fifth of its cells, spread evenly (section 1.6);
    `extra_current` (pA) adds to a population's I_e.
    """

    def __init__(self, layout: Layout, seed, *, readings: Readings = Readings(), ext_scale: Mapping[str, float] | None = None,
                 motor_scale: Mapping[str, float] | None = None, extra_current: Mapping[str, float] | None = None):
        self.layout, self.readings = layout, readings
        ext_scale, motor_scale, extra_current = dict(ext_scale or {}), dict(motor_scale or {}), dict(extra_current or {})
        pops, starts = layout.populations, layout.starts
        if unknown := (set(ext_scale) | set(motor_scale) | set(extra_current)) - set(starts):
            raise ValueError(f"no population {sorted(unknown)}")
        self.rng = np.random.Generator(np.random.PCG64(seed))
        n = layout.n_cells
        self._start = np.array([starts[q.name] for q in pops])
        self._stop = self._start + np.array([q.size for q in pops])
        self._model = np.array([3 if q.cell.model == 2 and readings.fsn_w == "above" else q.cell.model for q in pops])
        self._consts = np.array([_constants(q.cell) for q in pops])
        self._taus = np.array([(q.cell.tau_ex, q.cell.tau_in) for q in pops])
        self._reset = np.array([q.cell.V_reset for q in pops])
        self._adapt = np.array([q.cell.b for q in pops])
        self._i_e = np.array([q.cell.I_e + extra_current.get(q.name, 0.0) for q in pops])

        spread = p.EXT_SPREAD if readings.ext_spread == "half" else p.EXT_SPREAD / 2
        self.w_ext, self.state = np.empty(n), np.zeros((4, n))
        for q, a, b in zip(pops, self._start, self._stop):
            self.w_ext[a:b] = self.rng.uniform(q.cell.w_ext - spread, q.cell.w_ext + spread, b - a)
            lo, hi = (q.cell.E_L,) * 2 if readings.initial == "rest" else sorted((q.cell.V_reset, q.cell.V_th))
            self.state[0, a:b] = self.rng.uniform(lo, hi, b - a)

        groups = []  # population, first cell, stride, cells, rate in kHz
        every = round(1 / p.MOTOR_FRACTION)
        for i, (q, a) in enumerate(zip(pops, self._start)):
            rate = q.cell.nu_ext * ext_scale.get(q.name, 1.0)
            if q.name in motor_scale:
                for first in range(every):
                    size = len(range(first, q.size, every))
                    groups.append((i, a + first, every, size, rate * (motor_scale[q.name] if first == 0 else 1.0)))
            else:
                groups.append((i, a, 1, q.size, rate))
        g = np.array(groups, dtype=float)
        self._groups = tuple(g[:, i].astype(np.int64) for i in range(4)) + (g[:, 4].copy(),)

        self.links, ptrs, tgts, ptr_at, tgt_at = [], [], [], [], []
        for k in layout.links:
            src, dst = pops[layout.index(k.source)], pops[layout.index(k.target)]
            indptr, targets = draw_link(self.rng, src.size, dst.size, k.probability, k.source == k.target and not readings.self_links)
            ptr_at.append(sum(map(len, ptrs)))
            tgt_at.append(sum(map(len, tgts)))
            ptrs.append(indptr)
            tgts.append(targets)
            self.links.append((k, indptr, targets))
        src = np.array([layout.index(k.source) for k in layout.links], np.int64)
        dst = np.array([layout.index(k.target) for k in layout.links], np.int64)
        delay = np.array([round(k.delay_ms / p.DT_MS) for k in layout.links], np.int64)
        self._wiring = (src, dst, delay, np.array([k.weight for k in layout.links], float),
                        np.array([k.excitatory for k in layout.links], bool),
                        np.concatenate([np.zeros(0, np.int64), *ptrs]), np.concatenate([np.zeros(0, np.int32), *tgts]),
                        np.array(ptr_at, np.int64), np.array(tgt_at, np.int64))
        slots = int(delay.max(initial=0)) + 2
        self._buffers = np.zeros((slots, n)), np.zeros((slots, n))
        self.steps = 0

    def advance(self, n_steps: int, current: np.ndarray | None = None, into: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Spikes per population and step: of all cells, and of the recorded ones. `current` (pA, one value a step) goes to every
        cell of population `into`."""
        extra = np.zeros(n_steps) if current is None else np.asarray(current, float)
        if extra.shape != (n_steps,):
            raise ValueError("give one current value per step")
        pop = -1 if current is None else self.layout.index(into)
        shape = (len(self.layout.populations), n_steps)
        total, recorded = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
        _run(self.rng, n_steps, self.steps, self.state, self._start, self._stop, self._model, self._consts, self._taus, self._reset,
             self._adapt, self._i_e, self.w_ext, *self._groups, *self._wiring, *self._buffers, self.layout.scale, extra, pop, total,
             recorded)
        self.steps += n_steps
        if not np.isfinite(self.state).all():
            raise FloatingPointError("a cell left the finite numbers")
        return total, recorded


@dataclass(frozen=True)
class Record:
    """Spikes per 1 ms bin after the warm-up, by population."""

    total: dict[str, np.ndarray]
    recorded: dict[str, np.ndarray]
    sizes: dict[str, int]
    recorded_sizes: dict[str, int]

    def rate(self, name: str) -> float:
        """Mean firing rate over all cells, Hz."""
        return 1000.0 * float(self.total[name].mean()) / self.sizes[name]

    def activity(self, name: str) -> np.ndarray:
        """The paper's activity: firing rate in 1 ms bins, Hz, over N_p(1) cells."""
        return 1000.0 * self.recorded[name] / self.recorded_sizes[name]


def simulate(network: Network, keep_ms: int = p.KEEP_MS, warmup_ms: int = p.WARMUP_MS) -> Record:
    per_ms = round(1 / p.DT_MS)
    network.advance(warmup_ms * per_ms)
    total, recorded = network.advance(keep_ms * per_ms)
    names = [q.name for q in network.layout.populations]
    bins = [x.reshape(len(names), keep_ms, per_ms).sum(axis=2) for x in (total, recorded)]
    return Record(dict(zip(names, bins[0])), dict(zip(names, bins[1])), {q.name: q.size for q in network.layout.populations},
                  {k: network.layout.recorded(k) for k in names})
