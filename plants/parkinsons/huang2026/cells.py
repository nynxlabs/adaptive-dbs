"""The single-cell equations of Huang et al. (2026), Supplementary Table S1, each cell on its own.

Every function takes the state `y` (first axis: the variables named in STATES, V first) and returns dy/dt per ms.
Membrane equations are dV/dt = sum of currents, so capacitance is 1 uF/cm2. Currents in uA/cm2.

`i_syn` is the summed synaptic current, outward positive (it's subtracted). We haven't found its formula, or
the details of PY's Poisson input, `i_poisson`, so the caller supplies both. Neither has a default.
We haven't found start values either; `settled` gives the gates' resting values at a chosen voltage.
"""
from __future__ import annotations

import numpy as np

STATES = {
    "PY": ("V", "m", "h", "n", "mK"),
    "LTS": ("V", "m", "h", "n", "mK"),
    "cFS": ("V", "m", "h", "n"),
    "TC": ("V", "m", "h", "n", "hT", "hF", "hS"),
    "RE": ("V", "m", "h", "n", "mT", "hT"),
    "sFS": ("V", "h", "n", "mD", "hD"),
    "dMSN": ("V", "m", "h", "n", "M", "mL", "hL"),
    "iMSN": ("V", "m", "h", "n", "M", "mL", "hL"),
    "GPe": ("V", "h", "n", "r", "Ca"),
    "GPi": ("V", "h", "n", "r", "Ca"),
    "STN": ("V", "h", "n", "r", "c", "Ca"),
}


def _up(v, half, slope):
    """Boltzmann curve that rises with voltage."""
    return 1 / (1 + np.exp(-(v - half) / slope))


def _down(v, half, slope):
    return 1 / (1 + np.exp((v - half) / slope))


def _ratio(u):
    """u / (exp(u) - 1), with its limit 1 at u = 0."""
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 1e-9
    safe = np.where(small, 1.0, u)
    return np.where(small, 1.0, safe / np.expm1(safe))


# Table S1's voltages in the Na and K rates: alpha and beta of m, of h, of n
_CORTEX_MSN = (-54, -27, -50, -27, -52, -57)
_TC = (-22, 5, 2, 5, -10, -15)
_RE = (-42, -15, -38, -15, -40, -45)


def _spike_rates(v, at):
    """(alpha, beta) of m, h and n. PY, LTS, cFS, MSN, TC and RE share the form and differ in the voltages `at`."""
    return ((0.32 * 4 * _ratio(-(v - at[0]) / 4), 0.28 * 5 * _ratio((v - at[1]) / 5)),
            (0.128 * np.exp(-(v - at[2]) / 18), 4 / (1 + np.exp(-(v - at[3]) / 5))),
            (0.032 * 5 * _ratio(-(v - at[4]) / 5), 0.5 * np.exp(-(v - at[5]) / 40)))


def _m_rates(v):
    """(alpha, beta) of the M-type gate: PY, LTS, MSN."""
    return 0.0003209 * 9 * _ratio(-(v + 30) / 9), 0.0003209 * 9 * _ratio((v + 30) / 9)


def _open_close(rates, x):
    return rates[0] * (1 - x) - rates[1] * x


def _cortical(y, i_app, i_syn, m_current):
    v, m, h, n = y[:4]
    rm, rh, rn = _spike_rates(v, _CORTEX_MSN)
    ionic = 50 * m**3 * h * (v - 100) + 80 * n**4 * (v + 100) + 0.1 * (v + 61)
    gates = [_open_close(rm, m), _open_close(rh, h), _open_close(rn, n)]
    if m_current:
        ionic = ionic + 2 * y[4] * (v + 100)
        gates.append(_open_close(_m_rates(v), y[4]))
    return np.stack([i_app - ionic - i_syn, *gates])


def py(y, *, i_app, i_poisson, i_syn):
    """Cortical pyramidal cell."""
    return _cortical(y, i_app + i_poisson, i_syn, m_current=True)


def lts(y, *, i_app, i_syn):
    """Cortical low-threshold-spiking interneuron."""
    return _cortical(y, i_app, i_syn, m_current=True)


def cfs(y, *, i_app, i_syn):
    """Cortical fast-spiking interneuron: no M current."""
    return _cortical(y, i_app, i_syn, m_current=False)


def _tc_steady_tau(v):
    h_curve = _down(v, -68.9, 6.5)
    return {"hT": (_down(v, -83, 4), (30.8 + (211.4 + np.exp((v + 115.2) / 5)) / (1 + np.exp((v + 86) / 3.2))) / 3.73),
            "hF": (h_curve, np.exp((v + 183.6) / 15.24)),
            "hS": (h_curve, np.exp((v + 158.6) / 11.2) / np.exp((v + 75) / 5.5))}


def tc(y, *, i_syn):
    """Thalamic relay cell."""
    v, m, h, n, h_t, h_f, h_s = y
    rm, rh, rn = _spike_rates(v, _TC)
    slow = _tc_steady_tau(v)
    ionic = (90 * m**3 * h * (v - 50) + 80 * n**4 * (v + 100) + 0.01 * (v + 70) + 0.0172 * (v + 100)
             + 2 * _up(v, -59, 6.2)**2 * h_t * (v - 120) + 0.25 * h_f * h_s * (v + 40))
    return np.stack([-ionic - i_syn, _open_close(rm, m), _open_close(rh, h), _open_close(rn, n),
                     *((slow[k][0] - x) / slow[k][1] for k, x in (("hT", h_t), ("hF", h_f), ("hS", h_s)))])


def _re_steady_tau(v):
    return {"mT": (_up(v, -54, 7.4), 0.44 + 0.15 / (np.exp((v + 29) / 10) + np.exp(-(v + 104) / 15))),
            "hT": (_down(v, -82, 5), 22.7 + 0.27 / (np.exp((v + 50) / 4) + np.exp(-(v + 409) / 50)))}


def re(y, *, i_syn):
    """Thalamic reticular cell."""
    v, m, h, n, m_t, h_t = y
    rm, rh, rn = _spike_rates(v, _RE)
    slow = _re_steady_tau(v)
    ionic = (200 * m**3 * h * (v - 50) + 20 * n**4 * (v + 100) + 0.05 * (v + 90) + 3 * m_t**2 * h_t * (v - 120))
    return np.stack([-ionic - i_syn, _open_close(rm, m), _open_close(rh, h), _open_close(rn, n),
                     (slow["mT"][0] - m_t) / slow["mT"][1], (slow["hT"][0] - h_t) / slow["hT"][1]])


def _sfs_steady_tau(v):
    tau_n = (0.087 + 11.4 / (1 + np.exp((v + 14.6) / 8.6))) * (0.087 + 11.4 / (1 + np.exp(-(v - 1.3) / 18.7)))
    return {"h": (_down(v, -58.3, 6.7), 0.5 + 14 / (1 + np.exp((v + 60) / 12))), "n": (_up(v, -12.4, 6.8), tau_n),
            "mD": (_up(v, -50, 20), 2.0), "hD": (_down(v, -70, 6), 150.0)}


def sfs(y, *, i_gap, i_syn):
    """Striatal fast-spiking interneuron. `i_gap` comes from `gap_current`."""
    v, h, n, m_d, h_d = y
    slow = _sfs_steady_tau(v)
    ionic = (112.5 * _up(v, -24, 11.5)**3 * h * (v - 50) + 225 * n**2 * (v + 90) + 0.1 * (v + 70)
             + 6 * m_d**3 * h_d * (v + 90))
    return np.stack([-ionic - i_gap - i_syn,
                     *((slow[k][0] - x) / slow[k][1] for k, x in (("h", h), ("n", n), ("mD", m_d), ("hD", h_d)))])


def gap_current(v, coupled):
    """Sum of 0.1 (V - V_pre) over coupled sFS cells. We haven't found `coupled` (receiving, sending)."""
    coupled = np.asarray(coupled, dtype=float)
    return 0.1 * (coupled.sum(axis=1) * v - coupled @ v)


def l_type_flux(v):
    """q(V) of the MSN's calcium current (Table S1). V in mV."""
    v = np.asarray(v, dtype=float)
    k = 74.87 * v
    middle = (np.abs(k) <= 80) & (v != 0)
    k_mid = np.where(middle, k, 1.0)
    q = np.where(middle, (2e-3 - 1e-6 * np.exp(-k_mid)) / -np.expm1(-k_mid), np.where(k > 80, 2e-3, 1e-6))
    return np.where((v <= -9) | (v == 0), 0.0, q)


def _msn_steady_tau(v):
    return {"mL": (_up(v, -33, 6.7), 1 / (0.1194 * 9.005 * _ratio((v + 8.124) / 9.005) + 2.97 * np.exp(v / 31.4))),
            "hL": (_up(v, -13.4, 11.9), 14.77)}


def msn(y, *, direct: bool, pd: bool, i_syn):
    """Medium spiny neuron: dMSN when `direct`, else iMSN."""
    v, m, h, n, m_m, m_l, h_l = y
    rm, rh, rn = _spike_rates(v, _CORTEX_MSN)
    slow = _msn_steady_tau(v)
    i_ca = 4.25e-7 * m_l**2 * h_l * 2 * 96489 * v * (74.87 * v) * l_type_flux(v)
    i_kir = (0.175 if direct else 0.14) * (v + 82) / (1 + np.exp((v + 102) / 13))
    ionic = (100 * m**3 * h * (v - 50) + 80 * n**4 * (v + 100) + 0.1 * (v + 67)
             + (1.2 if pd else 2.0) * m_m * (v + 100) + i_ca + i_kir)
    return np.stack([-ionic - i_syn, _open_close(rm, m), _open_close(rh, h), _open_close(rn, n),
                     _open_close(_m_rates(v), m_m), (slow["mL"][0] - m_l) / slow["mL"][1],
                     (slow["hL"][0] - h_l) / slow["hL"][1]])


def _gp_steady_tau(v):
    tau = 0.05 + 0.27 / (1 + np.exp((v + 40) / 12))
    return {"h": (_down(v, -58, 12), tau / 0.05), "n": (_up(v, -50, 14), tau / 0.1), "r": (_down(v, -70, 2), 30.0)}


def _gp_calcium(v, r):
    return 0.5 * _up(v, -57, 2)**3 * r * (v - 120) + 0.15 * _up(v, -35, 2)**2 * (v - 120)


def gp(y, *, i_app, i_syn):
    """GPe or GPi cell: they differ only in I_app."""
    v, h, n, r, ca = y
    slow = _gp_steady_tau(v)
    i_ca = _gp_calcium(v, r)
    ionic = (120 * _up(v, -37, 10)**3 * h * (v - 55) + 30 * n**4 * (v + 80) + 0.1 * (v + 65) + i_ca
             + 10 * (v + 80) * ca / (ca + 10))
    return np.stack([i_app - ionic - i_syn, *((slow[k][0] - x) / slow[k][1] for k, x in (("h", h), ("n", n), ("r", r))),
                     1e-4 * (-i_ca - 15 * ca)])


def _stn_steady_tau(v):
    return {"h": (_down(v, -39, 3.1), (1 + 500 / (1 + np.exp((v + 57) / 3))) / 0.75),
            "n": (_up(v, -32, 8), (1 + 100 / (1 + np.exp((v + 80) / 26))) / 0.75),
            "r": (_down(v, -67, 2), (7.1 + 17.5 / (1 + np.exp((v + 68) / 2.2))) / 0.2),
            "c": (_up(v, -20, 8), (1 + 10 / (1 + np.exp((v + 80) / 26))) / 0.08)}


def _stn_calcium(v, r, c):
    b = _up(r, 0.4, 0.1) - 1 / (1 + np.exp(4))
    return 0.5 * _up(v, -63, 7.8)**3 * b**2 * (v - 140) + 2 * c**2 * (v - 140)


def stn(y, *, i_app, i_dbs, i_syn):
    """STN cell. A positive `i_dbs` depolarizes."""
    v, h, n, r, c, ca = y
    slow = _stn_steady_tau(v)
    i_ca = _stn_calcium(v, r, c)
    ionic = (37 * _up(v, -30, 15)**3 * h * (v - 55) + 45 * n**4 * (v + 80) + 2.25 * (v + 60) + i_ca
             + 20 * (v + 80) * ca / (ca + 15))
    return np.stack([i_app - ionic - i_syn + i_dbs,
                     *((slow[k][0] - x) / slow[k][1] for k, x in (("h", h), ("n", n), ("r", r), ("c", c))),
                     3.75e-5 * (-i_ca - 22.5 * ca)])


def settled(population: str, v):
    """The state with every gate (and calcium) at rest at `v`. Our helper, since we haven't found start values."""
    v = np.asarray(v, dtype=float)
    x = {}
    if "m" in STATES[population]:
        at = {"TC": _TC, "RE": _RE}.get(population, _CORTEX_MSN)
        x = {k: a / (a + b) for k, (a, b) in zip(("m", "h", "n"), _spike_rates(v, at))}
        a, b = _m_rates(v)
        x["mK"] = x["M"] = a / (a + b)
    curves = {"TC": _tc_steady_tau, "RE": _re_steady_tau, "sFS": _sfs_steady_tau, "dMSN": _msn_steady_tau,
              "iMSN": _msn_steady_tau, "GPe": _gp_steady_tau, "GPi": _gp_steady_tau, "STN": _stn_steady_tau}
    if population in curves:
        x |= {k: steady for k, (steady, _) in curves[population](v).items()}
    if population in ("GPe", "GPi"):
        x["Ca"] = -_gp_calcium(v, x["r"]) / 15
    elif population == "STN":
        x["Ca"] = -_stn_calcium(v, x["r"], x["c"]) / 22.5
    return np.stack([v, *(x[k] for k in STATES[population][1:])])
