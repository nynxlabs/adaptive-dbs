"""Pulse trains for STN DBS (dbs.model) and cortical stimulation (ctxstim.pulse).

DBS: monophasic rectangular +300 uA/cm2, 0.3 ms, the same instants in every STN cell
(dbs.waveform -> gap.dbs_waveform). The first pulse comes when a train starts; the train's
phase carries over between Plant.step() calls, and a change to another frequency keeps the last
pulse as the reference and doesn't lose it, even if it's due at the change (dbs.onset ->
gap.dbs_onset). Switching off stops at once.
"""
from __future__ import annotations

import numpy as np


class PulseTrain:
    """Per-network pulse train state. Frequency 0 (or None) means off."""

    def __init__(self, n_networks: int, amp: float, width_ms: float):
        self.n = n_networks
        self.default_amp = amp
        self.default_width = width_ms
        self.reset()

    def reset(self) -> None:
        self.period = np.full(self.n, np.inf)  # ms; inf = off
        self.origin = np.full(self.n, np.nan)  # time of a pulse onset in the current train
        self.amp = np.full(self.n, self.default_amp)
        self.width = np.full(self.n, self.default_width)

    def configure(self, spec: dict | None, t_now: float) -> None:
        """Set frequency / amplitude / width from a dict like {"freq_hz": 130, "amp": 300, "width_ms": 0.3}."""
        spec = spec or {}
        freq = np.broadcast_to(np.asarray(spec.get("freq_hz", 0.0), dtype=float), (self.n,))
        self.amp = np.broadcast_to(np.asarray(spec.get("amp", self.default_amp), dtype=float), (self.n,)).copy()
        old_width = self.width
        self.width = np.broadcast_to(np.asarray(spec.get("width_ms", self.default_width), dtype=float), (self.n,)).copy()
        new_period = np.where(freq > 0, 1000.0 / np.where(freq > 0, freq, 1.0), np.inf)
        for b in range(self.n):
            if not np.isfinite(new_period[b]):
                self.period[b], self.origin[b] = np.inf, np.nan
                continue
            if np.isfinite(self.period[b]):
                if new_period[b] != self.period[b]:
                    # keep the phase: the next onset is one new period after the last onset
                    k = np.floor((t_now - self.origin[b]) / self.period[b] + 1e-9)
                    last = self.origin[b] + k * self.period[b]
                    if t_now - last < old_width[b]:
                        # that pulse is due now or still running: the train goes on from it
                        # (last can exceed t_now by round-off)
                        self.origin[b] = min(last, t_now)
                    else:
                        self.origin[b] = max(last + new_period[b], t_now)
                # same frequency: the train continues unchanged
            else:
                self.origin[b] = t_now  # train starts now with a pulse
            self.period[b] = new_period[b]

    def current(self, t: np.ndarray, dt: float) -> np.ndarray:
        """Injected current at times t (shape (n_t,)) -> (n_t, n_networks)."""
        on = np.isfinite(self.period)
        if not on.any():
            return np.zeros((t.size, self.n))
        rel = t[:, None] - np.where(on, self.origin, 0.0)[None, :]
        period = np.where(on, self.period, 1.0)[None, :]
        phase = np.mod(rel, period)
        active = on[None, :] & (rel >= -1e-9) & (phase < self.width[None, :] - 1e-6)  # [onset, onset + width): width/dt steps
        return np.where(active, self.amp[None, :], 0.0)
