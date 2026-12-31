"""The parameter sets the two papers print, beside healthy() and full_parkinsonian().

TABLE3: Paper I Table 3's columns a-o (its caption). Column j is state g with
nu_d1d1 = nu_d2d2 = 0, as in the caption. Paper II's spectra use a, b, c, d, f and h.
CYCLES: Paper II § 5.1, the four limit cycles of its Fig. 8 a-d.
"""
from __future__ import annotations

from .params import Params, full_parkinsonian, healthy

_INDIRECT = {"d1e": 0.5, "d2e": 1.4}
_CORTEX = {"ee": 1.4, "ie": 1.4, "ei": -1.6, "ii": -1.6}
_NO_LOCAL = {"d1d1": 0.0, "d2d2": 0.0}


def _cortex(e: float, i: float) -> dict[str, float]:
    return {"ee": e, "ie": e, "ei": i, "ii": i}


def _h(nu=None, theta=None, **kw) -> Params:
    return healthy().with_changes(nu=nu, theta=theta, **kw)


TABLE3: dict[str, Params] = {
    "a": healthy(),
    "b": _h({"d1e": 0.4, "d2e": 0.1}, {"d1": 13.0, "d2": 13.0}),
    "c": _h(_INDIRECT),
    "d": _h({"p2p2": -0.03}),
    "e": _h(_INDIRECT | {"p2p2": -0.03}),
    "f": _h(_CORTEX),
    "g": _h(_INDIRECT | _CORTEX),
    "h": full_parkinsonian(),
    "i": _h(_NO_LOCAL),
    "j": _h(_INDIRECT | _CORTEX | _NO_LOCAL),
    "k": _h({"d1s": 0.3}),
    "l": _h({"d2s": 0.3}),
    "m": _h({"p1p2": 0.0}),
    "n": _h({"p2z": 0.4}),
    "o": _h({"ze": 0.2}),
}

CYCLES: dict[str, Params] = {
    "a": _h(_cortex(1.2, -1.3) | {"d2e": 1.7, "p2d2": -0.5, "p2p2": 0.0, "sp1": -0.07, "se": 0.6},
            {"p2": 4.0, "z": 5.0}, phi_n=30.0),
    "b": _h({"d2e": 0.3, "ze": 0.7, "sp1": -0.15}, {"p2": 4.0, "z": 20.0}, phi_n=30.0),
    "c": _h(_cortex(0.6, -0.8) | _INDIRECT | {"p2d2": -0.4, "p2p2": 0.0, "sp1": -0.04},
            {"p2": 7.0, "z": 6.0}, phi_n=20.0),
    "d": _h(_cortex(0.5, -0.7) | _INDIRECT | {"p2d2": -0.4, "p2p2": 0.0, "sp1": -0.07},
            {"p2": 5.0, "z": 4.0}, phi_n=30.0),
}


def gpe_lesion(xi: float) -> Params:
    """Paper II § 5.3: every connection leaving the GPe times xi."""
    p = healthy()
    return p.with_changes(nu={k: xi * p.nu[k] for k in ("p1p2", "p2p2", "zp2")})
