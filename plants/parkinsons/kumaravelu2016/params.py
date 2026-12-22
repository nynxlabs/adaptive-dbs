"""Every constant of the plant, each with the section, table or figure of the paper it comes from.
"Our choice" marks a value the paper does not give, "our reading" a point it leaves open.

Units (Appendix A): mV, ms, mS/cm2, uA/cm2. Capacitance 1 uF/cm2 (Appendix A).
"""
from __future__ import annotations

import copy
import math
from typing import Any

N_CELLS = 10  # §2, Fig. 1A: 10 cells in each of the eight populations
POPULATIONS = ("rs", "fsi", "dstr", "idstr", "stn", "gpe", "gpi", "th")  # §2, Fig. 1A
CM = 1.0  # Appendix A

# ------------------------------------------------------------------ cells
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0, v_peak=30.0)  # Table 7; equation §2.1, Appendix A
FSI = dict(a=0.1, b=0.2, c=-65.0, d=2.0, v_peak=30.0)  # Table 9; equation §2.1, Appendix A

MSN = dict(
    gl=0.1, El=-67.0,  # Table 6
    gNa=100.0, ENa=50.0,  # Table 6
    gK=80.0, EK=-100.0,  # Table 6
    Em=-100.0,  # Table 6 (gm comes from the state: Table 11)
)

STN = dict(
    gl=0.35, El=-60.0,  # Table 5
    gNa=49.0, ENa=60.0,  # Table 5
    gK=57.0, EK=-90.0,  # Table 5
    ga=5.0, Ea=-90.0,  # Table 5
    gT=5.0,  # Table 5 (reversal ECa, below)
    gL=15.0, tau_d2=130.0,  # Table 5
    gCaK=1.0, ECaK=-90.0, tau_r=2.0,  # Table 5
    eca_k=12.84, ca_o=2000.0, ca_i0=0.005,  # Table 5 (natural log: our reading; the base is not printed)
    ca_in=-5.18e-6, ca_decay=2e-3,  # Table 5 (d[Ca]i/dt)
)

GP = dict(  # Table 3; GPi uses the same values (Table 4)
    gl=0.1, El=-65.0,  # Table 3
    gNa=120.0, ENa=55.0,  # Table 3
    gK=30.0, EK=-80.0,  # Table 3
    gT=0.5, ET=0.0, tau_r=15.0,  # Table 3
    gCa=0.15, ECa=120.0,  # Table 3
    gahp=10.0, Eahp=-80.0, k1=10.0,  # Table 3
    phi_n=0.1, phi_h=0.05,  # §2.4, Appendix A (GPe)
    ca_eps=1e-4, ca_kca=15.0,  # §2.4, Appendix A (GPe; dCA/dt)
)
I_APP_GPE = 3.0  # §2.4, Table 3
I_APP_GPI = 3.0  # §2.4, Table 4

TH = dict(
    gl=0.05, El=-70.0,  # Table 2
    gNa=3.0, ENa=50.0,  # Table 2
    gK=5.0, EK=-75.0,  # Table 2
    gT=5.0, ET=0.0,  # Table 2
)
I_APP_TH = 1.2  # §2.5, Table 2

# ------------------------------------------------------------------ states
STATES = {  # Table 11
    "healthy": dict(gcostr_direct=0.07, gm=2.6, ggege=0.125),
    "pd": dict(gcostr_direct=0.026, gm=1.5, ggege=0.5),
}
GCOSTR_INDIRECT = 0.07  # Table 6, in both states (our reading: Table 11 changes the direct pathway only)

# ------------------------------------------------------------------ synapses
# kernel: "alpha" (§2.1), "biexp" (§2.3). Current I = g*(v - E)*S with
# S = gbar*kernel (Tables 2-10). td from Table 1 where Table 1 lists it.
# pre/post: population names; fan_in: inputs per post cell; wiring: see network.py.
SYNAPSES: dict[str, dict[str, Any]] = {
    "th_rs": dict(pre="th", post="rs", kernel="alpha", g=0.15, E=0.0, gbar=0.43, tau=5.0, td=5.6),  # Table 8, Table 1
    "fsi_rs": dict(pre="fsi", post="rs", kernel="alpha", g=0.2, E=-85.0, gbar=0.43, tau=5.0, td=1.0),  # Table 8
    "rs_fsi": dict(pre="rs", post="fsi", kernel="alpha", g=0.1, E=0.0, gbar=0.43, tau=5.0, td=1.0),  # Table 10
    # g of rs_dstr comes from the state (Table 11); rs_idstr keeps 0.07 (our reading, above)
    "rs_dstr": dict(pre="rs", post="dstr", kernel="alpha", g=None, E=0.0, gbar=0.43, tau=5.0, td=5.1),  # Table 6, Table 1
    "rs_idstr": dict(pre="rs", post="idstr", kernel="alpha", g=GCOSTR_INDIRECT, E=0.0, gbar=0.43, tau=5.0, td=5.1),  # Table 6, Table 1
    "rs_stn_ampa": dict(pre="rs", post="stn", kernel="biexp", g=0.15, E=0.0, gbar=0.43, tau_r=0.5, tau_d=2.49, td=5.9),  # Table 5, Table 1
    "rs_stn_nmda": dict(pre="rs", post="stn", kernel="biexp", g=0.003, E=0.0, gbar=0.43, tau_r=2.0, tau_d=90.0, td=5.9),  # Table 5 (its conductance, not §2.3's AMPA/NMDA ratio)
    "gpe_stn": dict(pre="gpe", post="stn", kernel="biexp", g=0.5, E=-85.0, gbar=0.3, tau_r=0.4, tau_d=7.7, td=4.0),  # Table 5 (its kinetics, not §2.3's), Table 1
    # g of the STN->GP synapses is per post cell, uniform around g_mean (Tables 3-4 give
    # only the mean; the width is our choice, uniform_halfwidth below)
    "stn_gpe_ampa": dict(pre="stn", post="gpe", kernel="biexp", g_mean=0.15, E=0.0, gbar=0.43, tau_r=0.4, tau_d=2.5, td=2.0),  # Table 3 (its kinetics, not §2.4's), Table 1
    "stn_gpe_nmda": dict(pre="stn", post="gpe", kernel="biexp", g_mean=0.001, E=0.0, gbar=0.43, tau_r=2.0, tau_d=67.0, td=2.0),  # Table 3
    "gpe_gpe": dict(pre="gpe", post="gpe", kernel="alpha", g=None, E=-85.0, gbar=0.3, tau=5.0, td=1.0),  # Table 3 (g = ggege, Table 11)
    "idstr_gpe": dict(pre="idstr", post="gpe", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=5.0),  # Table 3, Table 1
    "stn_gpi": dict(pre="stn", post="gpi", kernel="alpha", g_mean=0.15, E=0.0, gbar=0.43, tau=5.0, td=1.5),  # Table 4 (its kinetics, not §2.4's), Table 1
    "gpe_gpi": dict(pre="gpe", post="gpi", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=3.0),  # Table 4, Table 1
    "dstr_gpi": dict(pre="dstr", post="gpi", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=4.0),  # Table 4; td from Table 1 (Table 4 prints 5)
    "gpi_th": dict(pre="gpi", post="th", kernel="alpha", g=0.112, E=-85.0, gbar=0.3, tau=5.0, td=5.0),  # Table 2, Table 1
}

# Striatal collaterals: the kinetic gate of Table 6 (not the exponential of §2.2)
STR_GABA = dict(
    g_total=0.1,  # Table 6: ggaba = 0.1/N; N = fan-in is our reading (N is not defined)
    E=-80.0,  # Table 6
    tau_i=13.0,  # our choice; the paper gives no value
    fan_in=dict(dstr=3, idstr=4),  # §2.2, Table 6
)

FAN_IN = dict(  # inputs per post cell for the projections wired in network.py
    fsi_rs=4, rs_fsi=4,  # Tables 8, 10 (random)
    rs_stn=2,  # §2.3, Table 5; NMDA uses the same 2 (§2.3, not the NMDA row of Table 5)
    gpe_stn=2, stn_gp=2, gpe_gpe=2, gpe_gpi=2,  # Table 5, Tables 3-4, Table 3, Table 4
)
GP_STN_RECEIVERS = (0, 1, 2, 3, 4)  # §2.4, Fig. 1B; the 5/5 split is our reading

# ------------------------------------------------------------------ stimulation
DBS = dict(amp=300.0, width_ms=0.3)  # §2.6 (monophasic: our reading; the paper does not say)
CTX_STIM = dict(amp=300.0, width_ms=0.3, freq_hz=1.0)  # §3 (into RS and FSI: our reading)

# ------------------------------------------------------------------ simulation
DEFAULTS: dict[str, Any] = dict(
    state="healthy",  # Table 11
    n_networks=1,  # independent networks simulated side by side (each its own seed stream)
    seed_streams=None,  # if set, network b uses seed stream b % seed_streams (same networks, other stimuli)
    dt=0.01,  # §2
    backend="numba",  # "numba" (fast.py), "numpy" (the reference path) or "jax" (jaxnet.py, GPU); same model, same scheme
    threads=8,  # numba threads (networks run in parallel); 1 = serial
    dtype="float64",  # "float32" only with backend "jax" (PARITY.md judges it before any use)
    jax_platform=None,  # backend "jax": "cpu" or "gpu"; None = JAX's default device
    synapse_summation="sum",  # "sum" | "last"; the paper does not say, "sum" as in So, Kent & Grill 2012
    stn_ca_gates="calcium",  # "voltage" (Table 5 as printed) | "calcium" (§2.3; our reading)
    connectivity="paper",  # "paper" (§2) | "random" (§4.1, Fig. 8G-I)
    uniform_halfwidth=0.5,  # +/-50 % of the mean: our choice; the paper gives no value
    v0=-65.0, v0_jitter_mv=5.0,  # our choice; the paper gives no values
    spike_threshold_mv=-20.0,  # our choice; the paper gives no value
    record_v=False, record_every_ms=1.0,  # optional voltage traces in step()
    # Labelled candidates: alternate readings of ambiguous/contradicted items, OFF by default.
    # Never the default without the maintainers' OK.
    candidate_alpha_no_tau=False,  # S = gbar (t-td) e^{-(t-td)/tau} (§2.1, a labelled reading)
    candidate_alpha_peak_norm=False,  # alpha amplitude x e, so the alpha peaks at gbar_syn (§2.1, a labelled reading)
    candidate_syn_scale="product",  # "g_only" drops gbar_syn from S (units: §2.1, Appendix A)
    candidate_kinetics="tables",  # "text" uses §2.3-2.4's kinetics (GPe-STN, STN-GPe AMPA, STN-GPi)
    overrides={},  # e.g. {"gm": 1.5, "gcostr_direct": 0.026, "ggege": 0.5, "g_cosn_nmda": 0.0}
)


def make_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """DEFAULTS updated with ``config`` (a deep copy; unknown keys are an error)."""
    out = copy.deepcopy(DEFAULTS)
    for k, v in (config or {}).items():
        if k not in out:
            raise KeyError(f"unknown config key {k!r}; known: {sorted(out)}")
        out[k] = copy.deepcopy(v)
    if out["state"] not in STATES:
        raise ValueError(f"state must be one of {sorted(STATES)}")
    if out["synapse_summation"] not in ("sum", "last"):
        raise ValueError("synapse_summation must be 'sum' or 'last'")
    if out["stn_ca_gates"] not in ("voltage", "calcium"):
        raise ValueError("stn_ca_gates must be 'voltage' or 'calcium'")
    if out["candidate_syn_scale"] not in ("product", "g_only"):
        raise ValueError("candidate_syn_scale must be 'product' or 'g_only'")
    if out["candidate_kinetics"] not in ("tables", "text"):
        raise ValueError("candidate_kinetics must be 'tables' or 'text'")
    if out["backend"] not in ("numba", "numpy", "jax"):
        raise ValueError("backend must be 'numba', 'numpy' or 'jax'")
    if out["dtype"] not in ("float64", "float32"):
        raise ValueError("dtype must be 'float64' or 'float32'")
    if out["dtype"] != "float64" and out["backend"] != "jax":
        raise ValueError("dtype 'float32' needs backend 'jax'")
    if out["jax_platform"] not in (None, "cpu", "gpu", "cuda"):
        raise ValueError("jax_platform must be None, 'cpu', 'gpu' or 'cuda'")
    if out["connectivity"] not in ("paper", "random"):
        raise ValueError("connectivity must be 'paper' or 'random'")
    return out


def synapses_for(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """SYNAPSES as one plant uses them: the faithful table, or a labelled candidate reading."""
    syn = copy.deepcopy(SYNAPSES)
    if cfg["candidate_kinetics"] == "text":  # §2.3-2.4 instead of Tables 3-5
        syn["gpe_stn"].update(tau_r=1.1, tau_d=7.8)  # §2.3 (Baufreton 2009)
        syn["stn_gpe_ampa"].update(tau_r=0.5, tau_d=2.49)  # §2.4: 'identical to STN'
        syn["stn_gpi"] = dict(syn["stn_gpi"], kernel="biexp", tau_r=0.5, tau_d=2.49)  # §2.4: 'identical to those of STN-GPe'
        syn["stn_gpi"].pop("tau", None)
    for s in syn.values():
        if cfg["candidate_syn_scale"] == "g_only":  # S dimensionless, peak set by g alone
            s["gbar"] = 1.0
        if cfg["candidate_alpha_no_tau"] and s["kernel"] == "alpha":
            s["gbar"] = s["gbar"] * s["tau"]  # gbar (t-td) e^{-(t-td)/tau} = (gbar tau) ((t-td)/tau) e^{...}
        if cfg["candidate_alpha_peak_norm"] and s["kernel"] == "alpha":
            # §2.1 calls gbar_syn the maximal conductance; the printed alpha peaks at gbar_syn/e
            # (at t - td = tau), while the exponential and bi-exponential (through f) peak at gbar_syn
            s["gbar"] = s["gbar"] * math.e
    return syn
