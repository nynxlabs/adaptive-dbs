"""Every constant of the plant, each citing its spec item (papers/kumaravelu2016/spec.yaml)
or ledger entry (papers/kumaravelu2016/ledger.yaml).

Units (model.units): mV, ms, mS/cm2, uA/cm2. Capacitance 1 uF/cm2 (model.cm).
"""
from __future__ import annotations

import copy
import math
from typing import Any

N_CELLS = 10  # model.populations: 10 cells in each of the eight populations
POPULATIONS = ("rs", "fsi", "dstr", "idstr", "stn", "gpe", "gpi", "th")  # model.populations
CM = 1.0  # model.cm

# ------------------------------------------------------------------ cells
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0, v_peak=30.0)  # rs.params (Table 7), rs.equation
FSI = dict(a=0.1, b=0.2, c=-65.0, d=2.0, v_peak=30.0)  # fsi.params (Table 9), fsi.equation

MSN = dict(
    gl=0.1, El=-67.0,  # msn.il
    gNa=100.0, ENa=50.0,  # msn.ina
    gK=80.0, EK=-100.0,  # msn.ik
    Em=-100.0,  # msn.im (gm comes from the state: state.params)
)

STN = dict(
    gl=0.35, El=-60.0,  # stn.il
    gNa=49.0, ENa=60.0,  # stn.ina
    gK=57.0, EK=-90.0,  # stn.ik
    ga=5.0, Ea=-90.0,  # stn.ia
    gT=5.0,  # stn.it (reversal ECa, stn.eca)
    gL=15.0, tau_d2=130.0,  # stn.il_ca
    gCaK=1.0, ECaK=-90.0, tau_r=2.0,  # stn.icak
    eca_k=12.84, ca_o=2000.0, ca_i0=0.005,  # stn.eca (natural log: gap.stn_eca_log)
    ca_in=-5.18e-6, ca_decay=2e-3,  # stn.equation (d[Ca]i/dt)
)

GP = dict(  # gpe.* items; GPi uses the same values (gpi.ionic)
    gl=0.1, El=-65.0,  # gpe.il
    gNa=120.0, ENa=55.0,  # gpe.ina
    gK=30.0, EK=-80.0,  # gpe.ik
    gT=0.5, ET=0.0, tau_r=15.0,  # gpe.it
    gCa=0.15, ECa=120.0,  # gpe.ica
    gahp=10.0, Eahp=-80.0, k1=10.0,  # gpe.iahp
    phi_n=0.1, phi_h=0.05,  # gpe.equation
    ca_eps=1e-4, ca_kca=15.0,  # gpe.equation (dCA/dt)
)
I_APP_GPE = 3.0  # gpe.iapp
I_APP_GPI = 3.0  # gpi.iapp

TH = dict(
    gl=0.05, El=-70.0,  # th.il
    gNa=3.0, ENa=50.0,  # th.ina
    gK=5.0, EK=-75.0,  # th.ik
    gT=5.0, ET=0.0,  # th.it
)
I_APP_TH = 1.2  # th.iapp

# ------------------------------------------------------------------ states
STATES = {  # state.params (Table 11)
    "healthy": dict(gcostr_direct=0.07, gm=2.6, ggege=0.125),
    "pd": dict(gcostr_direct=0.026, gm=1.5, ggege=0.5),
}
GCOSTR_INDIRECT = 0.07  # state.gcostr_indirect -> gap.gcostr_indirect (both states)

# ------------------------------------------------------------------ synapses
# kernel: "alpha" (syn.alpha), "biexp" (syn.biexponential). Current I = g*(v - E)*S with
# S = gbar*kernel (syn.current_form). td from Table 1 (syn.delays) where Table 1 lists it.
# pre/post: population names; fan_in: inputs per post cell; wiring: see network.py.
SYNAPSES: dict[str, dict[str, Any]] = {
    "th_rs": dict(pre="th", post="rs", kernel="alpha", g=0.15, E=0.0, gbar=0.43, tau=5.0, td=5.6),  # syn.th_rs
    "fsi_rs": dict(pre="fsi", post="rs", kernel="alpha", g=0.2, E=-85.0, gbar=0.43, tau=5.0, td=1.0),  # syn.fsi_rs
    "rs_fsi": dict(pre="rs", post="fsi", kernel="alpha", g=0.1, E=0.0, gbar=0.43, tau=5.0, td=1.0),  # syn.rs_fsi
    # g of rs_dstr comes from the state (state.params); rs_idstr keeps 0.07 (gap.gcostr_indirect)
    "rs_dstr": dict(pre="rs", post="dstr", kernel="alpha", g=None, E=0.0, gbar=0.43, tau=5.0, td=5.1),  # syn.rs_str
    "rs_idstr": dict(pre="rs", post="idstr", kernel="alpha", g=GCOSTR_INDIRECT, E=0.0, gbar=0.43, tau=5.0, td=5.1),  # syn.rs_str
    "rs_stn_ampa": dict(pre="rs", post="stn", kernel="biexp", g=0.15, E=0.0, gbar=0.43, tau_r=0.5, tau_d=2.49, td=5.9),  # syn.rs_stn_ampa
    "rs_stn_nmda": dict(pre="rs", post="stn", kernel="biexp", g=0.003, E=0.0, gbar=0.43, tau_r=2.0, tau_d=90.0, td=5.9),  # syn.rs_stn_nmda, gap.ampa_nmda_ratio
    "gpe_stn": dict(pre="gpe", post="stn", kernel="biexp", g=0.5, E=-85.0, gbar=0.3, tau_r=0.4, tau_d=7.7, td=4.0),  # syn.gpe_stn -> gap.gpe_stn_kinetics
    # g of the STN->GP synapses is per post cell, uniform around g_mean (gap.stn_gp_uniform_range)
    "stn_gpe_ampa": dict(pre="stn", post="gpe", kernel="biexp", g_mean=0.15, E=0.0, gbar=0.43, tau_r=0.4, tau_d=2.5, td=2.0),  # syn.stn_gpe_ampa -> gap.stn_gpe_ampa_kinetics
    "stn_gpe_nmda": dict(pre="stn", post="gpe", kernel="biexp", g_mean=0.001, E=0.0, gbar=0.43, tau_r=2.0, tau_d=67.0, td=2.0),  # syn.stn_gpe_nmda
    "gpe_gpe": dict(pre="gpe", post="gpe", kernel="alpha", g=None, E=-85.0, gbar=0.3, tau=5.0, td=1.0),  # syn.gpe_gpe (g = ggege, state.params)
    "idstr_gpe": dict(pre="idstr", post="gpe", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=5.0),  # syn.idstr_gpe
    "stn_gpi": dict(pre="stn", post="gpi", kernel="alpha", g_mean=0.15, E=0.0, gbar=0.43, tau=5.0, td=1.5),  # syn.stn_gpi -> gap.stn_gpi_kinetics
    "gpe_gpi": dict(pre="gpe", post="gpi", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=3.0),  # syn.gpe_gpi
    "dstr_gpi": dict(pre="dstr", post="gpi", kernel="alpha", g=0.5, E=-85.0, gbar=0.3, tau=5.0, td=4.0),  # syn.dstr_gpi -> gap.dstr_gpi_delay
    "gpi_th": dict(pre="gpi", post="th", kernel="alpha", g=0.112, E=-85.0, gbar=0.3, tau=5.0, td=5.0),  # syn.gpi_th
}

# Striatal collaterals: Table 6 kinetic gate (syn.str_str -> gap.str_gaba_form)
STR_GABA = dict(
    g_total=0.1,  # syn.str_str: ggaba = 0.1/N, N = fan-in (gap.str_gaba_n)
    E=-80.0,  # syn.str_str
    tau_i=13.0,  # syn.str_gaba_tau_i -> gap.str_gaba_tau_i (convention, open question)
    fan_in=dict(dstr=3, idstr=4),  # syn.str_str_fan_in
)

FAN_IN = dict(  # inputs per post cell for the projections wired in network.py
    fsi_rs=4, rs_fsi=4,  # syn.fsi_rs, syn.rs_fsi (random)
    rs_stn=2,  # syn.rs_stn_ampa; NMDA uses the same 2 (gap.stn_nmda_fan_in)
    gpe_stn=2, stn_gp=2, gpe_gpe=2, gpe_gpi=2,  # syn.gpe_stn, syn.stn_gpe_ampa, syn.gpe_gpe, syn.gpe_gpi
)
GP_STN_RECEIVERS = (0, 1, 2, 3, 4)  # conn.gp_stn_receivers -> gap.gp_stn_receivers

# ------------------------------------------------------------------ stimulation
DBS = dict(amp=300.0, width_ms=0.3)  # dbs.model (monophasic: gap.dbs_waveform)
CTX_STIM = dict(amp=300.0, width_ms=0.3, freq_hz=1.0)  # ctxstim.pulse (RS and FSI: gap.ctxstim_targets)

# ------------------------------------------------------------------ simulation
DEFAULTS: dict[str, Any] = dict(
    state="healthy",  # state.params
    n_networks=1,  # independent networks simulated side by side (each its own seed stream)
    seed_streams=None,  # if set, network b uses seed stream b % seed_streams (same networks, other stimuli)
    dt=0.01,  # sim.dt
    backend="numba",  # "numba" (fast.py), "numpy" (the reference path) or "jax" (jaxnet.py, GPU); same model, same scheme
    threads=8,  # numba threads (networks run in parallel); 1 = serial
    dtype="float64",  # "float32" only with backend "jax" (PARITY.md judges it before any use)
    jax_platform=None,  # backend "jax": "cpu" or "gpu"; None = JAX's default device
    synapse_summation="sum",  # syn.spike_summation -> gap.spike_summation ("sum" | "last")
    stn_ca_gates="calcium",  # stn.icak / stn.d2_gate -> gap.stn_ca_gates ("voltage" | "calcium")
    connectivity="paper",  # conn.* ("paper" | "random": conn.stochastic_variant, Fig. 8G-I)
    uniform_halfwidth=0.5,  # syn.stn_gp_uniform_range -> gap.stn_gp_uniform_range
    v0=-65.0, v0_jitter_mv=5.0,  # sim.initial_conditions -> gap.initial_conditions
    spike_threshold_mv=-20.0,  # sim.spike_detection -> gap.spike_detection
    record_v=False, record_every_ms=1.0,  # optional voltage traces in step()
    # Labelled candidates: alternate readings of ambiguous/contradicted items, OFF by default.
    # Never the default without the maintainers' OK (ledger: cand.*).
    candidate_alpha_no_tau=False,  # cand.alpha_no_tau: S = gbar (t-td) e^{-(t-td)/tau} (syn.alpha, a labelled reading)
    candidate_alpha_peak_norm=False,  # cand.alpha_peak_norm: alpha amplitude x e, so the alpha peaks at gbar_syn (syn.alpha, a labelled reading)
    candidate_syn_scale="product",  # cand.syn_g_only: "g_only" drops gbar_syn from S (syn.units)
    candidate_kinetics="tables",  # cand.prose_kinetics: "text" uses §2.3-2.4's kinetics (syn.gpe_stn, syn.stn_gpe_ampa, syn.stn_gpi)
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
    if cfg["candidate_kinetics"] == "text":  # cand.prose_kinetics
        syn["gpe_stn"].update(tau_r=1.1, tau_d=7.8)  # §2.3 (Baufreton 2009)
        syn["stn_gpe_ampa"].update(tau_r=0.5, tau_d=2.49)  # §2.4: 'identical to STN'
        syn["stn_gpi"] = dict(syn["stn_gpi"], kernel="biexp", tau_r=0.5, tau_d=2.49)  # §2.4: 'identical to those of STN-GPe'
        syn["stn_gpi"].pop("tau", None)
    for s in syn.values():
        if cfg["candidate_syn_scale"] == "g_only":  # cand.syn_g_only: S dimensionless, peak set by g alone
            s["gbar"] = 1.0
        if cfg["candidate_alpha_no_tau"] and s["kernel"] == "alpha":  # cand.alpha_no_tau
            s["gbar"] = s["gbar"] * s["tau"]  # gbar (t-td) e^{-(t-td)/tau} = (gbar tau) ((t-td)/tau) e^{...}
        if cfg["candidate_alpha_peak_norm"] and s["kernel"] == "alpha":  # cand.alpha_peak_norm
            # §2.1 calls gbar_syn the maximal conductance; the printed alpha peaks at gbar_syn/e
            # (at t - td = tau), while the exponential and bi-exponential (through f) peak at gbar_syn
            s["gbar"] = s["gbar"] * math.e
    return syn
