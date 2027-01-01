"""The controller settings of Bahadori-Jahromi, Salehi, Madadi Asl & Valizadeh 2023 (Front Hum
Neurosci 16:1013155, CC BY 4.0), from the paper only:

    e(t) = (beta_measured - beta_target) / beta_target          Eq. 19
    u(t) = K_p e(t), K_p = 5, every T_s = 50 ms                 Eq. 20, §2.5
    amplitude held between 0 and 2 mA                           Fig. 5 caption

That is the shared `ProportionalController` with kp = K_p / beta_target, u0 = 0 and no rate limit, so it's
reused as it is. licenses.yaml: `controller.bahadori2023`.
"""
from __future__ import annotations

from adapters.interface import SignalNeed, StimCommand, StimParam
from controllers.parkinsons.baselines.open_loop import ContinuousDBS
from controllers.parkinsons.baselines.pi import ProportionalController

BAHADORI2023 = dict(kp=5.0, ts_ms=50.0, u_min_ma=0.0, u_max_ma=2.0, amplitude_ma=2.0, frequency_hz=130.0)


def bahadori2023_adbs(biomarker: SignalNeed, target: float, *, frequency_hz: float = BAHADORI2023["frequency_hz"],
                      ts_ms: float = BAHADORI2023["ts_ms"], amplitude: str = "u") -> ProportionalController:
    """The paper's proportional amplitude controller. `target` is in the biomarker's units; it has no
    default because the paper measures it (the largest beta ARV of the normal state, §2.5).

    `amplitude`: "u" (the default) delivers u(t) itself, in mA. "u_times_i" delivers u(t) x 2 mA. Both
    are held to 0-2 mA.
    """
    if target <= 0:
        raise ValueError("the target must be positive: Eq. 19 divides by it")
    if amplitude not in ("u", "u_times_i"):
        raise ValueError("amplitude is 'u' or 'u_times_i'")
    p = BAHADORI2023
    gain = p["kp"] * (p["amplitude_ma"] if amplitude == "u_times_i" else 1.0)
    return ProportionalController(biomarker, target, param=StimParam.AMPLITUDE, kp=gain / target,
                                  u_min=p["u_min_ma"], u_max=p["u_max_ma"], u0=0.0,
                                  on_settings=StimCommand(frequency_hz=frequency_hz),
                                  control_period_s=ts_ms / 1000.0)


def bahadori2023_cdbs(*, frequency_hz: float = BAHADORI2023["frequency_hz"],
                      ts_ms: float = BAHADORI2023["ts_ms"]) -> ContinuousDBS:
    """The open-loop comparison (§2.3): 130 Hz at a fixed 2 mA."""
    return ContinuousDBS(frequency_hz, amplitude=BAHADORI2023["amplitude_ma"], control_period_s=ts_ms / 1000.0)
