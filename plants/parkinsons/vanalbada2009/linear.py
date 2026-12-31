"""Linear analysis of the BGTCS around its low fixed point, for the spatially uniform mode (k = 0).

Paper II § 3.2: with deviations going as exp(-i w t), the nine populations obey
    diag(D_e, 1, ..., 1) x = L(w) K(w) x + L(w) G_sn phi_n e_s,
    D_e = (1 - i w/gamma_e)^2,  L = 1/((1 - i w/alpha)(1 - i w/beta)),  K_ab = G_ab exp(i w tau_ab).
We solve the 9 x 9 system as it stands, and test it against the same system eliminated by hand. A state is
stable when every root of det M(w) = 0 has Im w < 0.
Frequencies are in Hz, w in rad/s, gains have no unit.
"""
from __future__ import annotations

import numpy as np

from .fixed_point import fixed_point
from .params import CONNECTIONS, IDX, POPS, Params

# Gains that move together (random connectivity, Paper I; Paper II Table 2).
PAIRED = {"ee": ("ee", "ie"), "ei": ("ei", "ii"), "es": ("es", "is")}
Loops = tuple[tuple[str, ...], ...]


def slopes(p: Params, rates: dict[str, float] | None = None) -> dict[str, float]:
    """rho_a = dQ_a/dV_a at the fixed point (s^-1 per mV)."""
    r = fixed_point(p) if rates is None else rates
    return {a: r[a] / p.sigma * (1 - r[a] / p.qmax[a]) for a in POPS}


def gains(p: Params) -> dict[str, float]:
    """G_ab = rho_a nu_ab for every connection, and "sn" for the brainstem input."""
    rho = slopes(p)
    return {a + b: rho[a] * p.nu[a + b] for a, b in CONNECTIONS} | {"sn": rho["s"] * p.nu["sn"]}


def _filters(p: Params, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    L = 1.0 / ((1 - 1j * w / p.alpha) * (1 - 1j * w / p.beta))
    return L, (1 - 1j * w / p.gamma_e) ** 2


def system(p: Params, G: dict[str, float], w) -> np.ndarray:
    """M(w), shape (len(w), 9, 9)."""
    w = np.atleast_1d(np.asarray(w, dtype=complex))
    L, De = _filters(p, w)
    M = np.zeros((len(w), len(POPS), len(POPS)), dtype=complex)
    M[:, range(len(POPS)), range(len(POPS))] = 1.0
    M[:, IDX["e"], IDX["e"]] = De
    for a, b in CONNECTIONS:
        M[:, IDX[a], IDX[b]] -= L * G[a + b] * np.exp(1j * w * p.tau[a + b])
    return M


def response(p: Params, f_hz: np.ndarray, leave_out: Loops = ()) -> np.ndarray:
    """phi_a / phi_n for every population: complex, shape (len(f), 9). With ``leave_out`` (see ``det``)
    only the cortical column is meaningful, and only for loops through e."""
    G, w = gains(p), 2 * np.pi * np.asarray(f_hz, dtype=float)
    rhs = np.zeros((len(w), len(POPS), 1), dtype=complex)
    rhs[:, IDX["s"], 0] = _filters(p, w)[0] * G["sn"]
    x = np.linalg.solve(system(p, G, w), rhs)[:, :, 0]
    return x * (det(p, G, w) / det(p, G, w, leave_out))[:, None] if leave_out else x


def det(p: Params, G: dict[str, float], w, leave_out: Loops = ()) -> np.ndarray:
    """det M(w). ``leave_out`` lists closed loops, each as its populations in order, e.g.
    (("e", "s", "p1", "d1"),): those loops' terms are dropped from the determinant, every connection
    in them staying. The loops must share a population pairwise, so that no term holds two of them."""
    w = np.atleast_1d(np.asarray(w, dtype=complex))
    M = system(p, G, w)
    d = np.linalg.det(M)
    for path in leave_out:
        if len(path) < 2:
            raise ValueError(f"a loop needs at least two populations, got {path}")
        loop = 1.0
        for a, b in zip(path, path[1:] + path[:1]):
            loop = loop * -M[:, IDX[a], IDX[b]]                 # L K_ab
        rest = [IDX[a] for a in POPS if a not in path]
        d = d + loop * np.linalg.det(M[:, rest][:, :, rest])
    return d


def unstable_roots(p: Params, G: dict[str, float] | None = None, leave_out: Loops = (),
                   f_max: float = 2000.0) -> int:
    """Number of roots with Im w > 0 (argument principle), for the state's own gains or for ``G``.
    det M / D_e has no poles there and goes to 1 far out, so its winding along the real axis counts them.
    The grid is halved wherever the phase still turns by more than 0.3 rad between two points."""
    G = gains(p) if G is None else G
    val = lambda f: det(p, G, 2 * np.pi * f, leave_out) / _filters(p, 2 * np.pi * f)[1]
    f = np.concatenate([np.arange(0.0, 200.0, 0.1), np.geomspace(200.0, f_max, 500)])
    d = val(f)
    for _ in range(40):
        k = np.nonzero(np.abs(np.angle(d[1:] / d[:-1])) > 0.3)[0]
        if not len(k):
            break
        mid = 0.5 * (f[k] + f[k + 1])
        f, d = np.insert(f, k + 1, mid), np.insert(d, k + 1, val(mid))
    else:
        raise RuntimeError("a root sits on the real axis: the state is marginal")
    return int(round(np.angle(d[1:] / d[:-1]).sum() / np.pi))  # negative w mirrors positive w


def roots(p: Params, leave_out: Loops = (), f_max: float = 60.0, decay_max: float = 20.0) -> np.ndarray:
    """Dispersion roots as complex frequencies w/(2 pi) in Hz with 0 <= Re < f_max and
    Im > -decay_max, least damped first. Newton from a 1 Hz grid."""
    G = gains(p)
    z = (np.arange(0, f_max, 1.0)[:, None] - 1j * np.arange(0, decay_max, 1.0)[None]).ravel()
    val = lambda f: det(p, G, 2 * np.pi * f, leave_out)
    h = 1e-5
    for _ in range(60):
        step = val(z) * 2 * h / (val(z + h) - val(z - h))
        z = z - step * np.minimum(1.0, 1.0 / np.maximum(np.abs(step), 1e-300))  # at most 1 Hz a step
    ok = (np.abs(step) < 1e-8) & (z.real > -1e-6) & (z.real < f_max) & (z.imag > -decay_max)
    found: list[complex] = []
    for r in z[ok]:
        if all(abs(r - q) > 1e-4 for q in found):
            found.append(complex(r))
    return np.array(sorted(found, key=lambda r: -r.imag))


def thresholds(p: Params, name: str, leave_out: Loops = (), f_max: float = 200.0,
               df: float = 0.02) -> dict[str, tuple[float, float] | None]:
    """The nearest values of one gain, above and below its own, at which the state turns unstable,
    each as (gain, frequency in Hz), or None. The other gains stay put; "ee", "ei" and "es" move with
    their inhibitory-cell twins. The determinant is linear in one gain (or a pair in one column), so
    the gain that puts a root at a real w is g(w) = -det(g=0) / (det(g=1) - det(g=0)); instabilities
    are where g is real."""
    G, group = gains(p), PAIRED.get(name, (name,))

    def g(f):
        w = 2 * np.pi * np.atleast_1d(f)
        d0 = det(p, G | {k: 0.0 for k in group}, w, leave_out)
        d1 = det(p, G | {k: 1.0 for k in group}, w, leave_out)
        return -d0 / (d1 - d0)

    f = np.arange(df, f_max, df)
    v = g(f)
    hits = [(float(g(0.0)[0].real), 0.0)]
    for k in np.nonzero(np.signbit(v.imag[:-1]) != np.signbit(v.imag[1:]))[0]:
        lo, hi, neg = f[k], f[k + 1], np.signbit(v.imag[k])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if np.signbit(g(mid)[0].imag) == neg:
                lo = mid
            else:
                hi = mid
        c = g(lo)[0]
        if abs(c.imag) < 1e-6 * max(1.0, abs(c.real)):  # a zero of Im g, not a pole
            hits.append((float(c.real), float(lo)))
    g0 = G[group[0]]
    up, down = [h for h in hits if h[0] > g0], [h for h in hits if h[0] < g0]
    return {"upper": min(up, default=None), "lower": max(down, default=None)}
