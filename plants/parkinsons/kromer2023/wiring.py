"""Who connects to whom (§2.1.3, Fig. 1C): N-, D- and S-networks on a line of coordinates.

Every cell sends a fixed number of connections to the postsynaptic cells nearest to its own coordinate.

- N: the nearest ones.
- D: as N, then 10% of each pathway's connections, picked at random, move to the cell nearest to the
  coordinate shifted by d = 0.15 L.
- S: the nearest cell and then only every second one.

Our choices: positions include both ends of [-L/2, L/2]; a GPe cell doesn't inhibit itself (`autapses`
turns that on); all five pathways are disturbed in D and S; a moved connection never lands on a cell the
sender already reaches; and a target past the end of the line becomes the last free cell there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import D_SHARE, D_SHIFT, JITTER, N_CELLS, N_OUT

KINDS = ("N", "D", "S")
PATHWAYS = {"ctx_stn": ("ctx", "stn"), "msn_gpe": ("msn", "gpe"), "gpe_stn": ("gpe", "stn"),
            "gpe_gpe": ("gpe", "gpe"), "stn_gpe": ("stn", "gpe")}


@dataclass(frozen=True)
class Wiring:
    """`s[pop]`: coordinates. `targets[pathway]`: (senders, connections) target indices; -1 is a cut one.
    `ctx_msn[i]`: the MSN nearest to cortical cell i."""

    kind: str
    s: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    ctx_msn: np.ndarray

    def in_degree(self, pathway: str) -> np.ndarray:
        t = self.targets[pathway].ravel()
        return np.bincount(t[t >= 0], minlength=len(self.s[PATHWAYS[pathway][1]]))

    def center(self, pop: str, n: int = 1) -> np.ndarray:
        """The `n` cells nearest to coordinate 0, nearest first."""
        return np.argsort(np.abs(self.s[pop]), kind="stable")[:n]

    def cut(self, pathway: str, cells: np.ndarray) -> Wiring:
        """This wiring without the pathway's connections onto `cells` (Fig. 4)."""
        t = self.targets[pathway].copy()
        t[np.isin(t, cells)] = -1
        return Wiring(self.kind, self.s, {**self.targets, pathway: t}, self.ctx_msn)


def _nearest(x: float, s_post: np.ndarray, m: int, skip: bool, banned: int) -> np.ndarray:
    d = np.abs(s_post - x)
    if banned >= 0:
        d[banned] = np.inf
    if skip:
        first = int(np.argmin(d))
        d[(np.arange(len(d)) - first) % 2 == 1] = np.inf
    pick = np.argsort(d, kind="stable")[:m]
    if not np.isfinite(d[pick]).all():
        raise ValueError("more connections than cells to reach")
    return pick


def build_wiring(kind: str, n_stn_gpe: int, rng: np.random.Generator, *, autapses: bool = False,
                 share: float = D_SHARE, shift: float = D_SHIFT, n_cells: dict[str, int] | None = None) -> Wiring:
    if kind not in KINDS:
        raise ValueError(f"network is one of {KINDS}, not {kind!r}")
    sizes = n_cells or N_CELLS
    s = {p: np.linspace(-0.5, 0.5, n) + rng.uniform(0.0, JITTER[p], n) for p, n in sizes.items()}
    targets = {}
    for name, (pre, post) in PATHWAYS.items():
        m = n_stn_gpe if name == "stn_gpe" else N_OUT[name]
        self_ban = pre == post and not autapses
        t = np.stack([_nearest(x, s[post], m, kind == "S", i if self_ban else -1) for i, x in enumerate(s[pre])])
        if kind == "D":
            moved = rng.choice(t.size, round(share * t.size), replace=False)
            for i, j in zip(*np.unravel_index(np.sort(moved), t.shape)):
                d = np.abs(s[post] - shift - s[pre][i])
                d[t[i]] = np.inf
                if self_ban:
                    d[i] = np.inf
                t[i, j] = np.argmin(d)
        targets[name] = t.astype(np.int64)
    ctx_msn = np.array([np.argmin(np.abs(s["msn"] - x)) for x in s["ctx"]], dtype=np.int64)
    return Wiring(kind, s, targets, ctx_msn)
