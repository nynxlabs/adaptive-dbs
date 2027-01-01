"""The dual-threshold rule of Bronte-Stewart et al. 2020, with the ramp rates of Petrucci et al. 2021.

**A port, not a replication:** the rule was tested in people. Here it runs on simulated circuits, so nothing it
does here reproduces, or fails to reproduce, a clinical result.

The law itself is the shared `DualThreshold`; this sets its thresholds and its ramps. licenses.yaml:
`controller.brontestewart2020`.
"""
from __future__ import annotations

from adapters.interface import SignalNeed
from controllers.parkinsons.baselines.threshold import DualThreshold

# Petrucci et al. 2021: the rates that study started from, in mA/s at 1 kOhm. Most of its participants ended
# lower (up 0.0625 to 0.25, down 0.071 to 0.215)
RAMP_UP_PER_S = 0.25
RAMP_DOWN_PER_S = 0.125


def dual_thresholds(beta_at_min: float, beta_at_max: float) -> tuple[float, float]:
    """(lower, upper) from an amplitude titration: upper is the beta at Vmin, the least amplitude with an
    acceptable benefit; lower is halfway between it and the beta at Vmax, the most without side effects."""
    if not beta_at_max < beta_at_min:
        raise ValueError("beta at Vmax must be below beta at Vmin: the rule assumes stimulation lowers it")
    return (beta_at_min + beta_at_max) / 2, beta_at_min


def dual_threshold(biomarker: SignalNeed, *, beta_at_min: float, beta_at_max: float, amp_min: float,
                   amp_max: float, control_period_s: float, ramp_up_per_s: float = RAMP_UP_PER_S,
                   ramp_down_per_s: float = RAMP_DOWN_PER_S, **kw) -> DualThreshold:
    """Increase above the upper threshold, hold between the two, decrease below the lower, inside [Vmin, Vmax].
    We didn't find a starting amplitude (`amp_start`, default `amp_min`); at these rates it takes up to 15 s to
    wear off. The paper reads beta power; with a beta amplitude the halfway point sits a little lower."""
    lower, upper = dual_thresholds(beta_at_min, beta_at_max)
    return DualThreshold(biomarker, lower, upper, mode="amplitude", amp_min=amp_min, amp_max=amp_max,
                         ramp_up_per_s=ramp_up_per_s, ramp_down_per_s=ramp_down_per_s,
                         control_period_s=control_period_s, **kw)
