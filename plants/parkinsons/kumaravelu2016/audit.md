# Equation-by-equation audit (nov 6 2026)

Every synapse kernel, conductance, unit, sign and delay of the plant against the PMC author
manuscript (PMC4975943): the equations, Tables 1-11 and the text. Quotes are short; the
section is where to read the rest. "Code" names where the plant does it.

**Result: no place where the code departs from the printed model.** Cited-work intake (So, Kent &
Grill 2012, PMC author manuscript) settles rows 5 and 6 in favour of the default. We found nothing
to fix in the faithful default. Other readings of ambiguous items (e.g. the synaptic units,
`syn.units`) are labelled candidates (ledger `cand.*`), off by default.

| # | What | Manuscript | Code | Verdict |
| --- | --- | --- | --- | --- |
| 1 | Alpha kernel | §2.1, Tables 2-4, 6, 8, 10: S = gbar_syn·((t−td)/τ)·e^(−(t−td)/τ); the MathML has (t−td) over τ in every instance | `synapses.alpha_kernel`, `KernelSet` (exact propagation; `test_kernel_propagation_matches_formula`) | match |
| 2 | Exponential kernel | §2.2: S = gbar_syn·e^(−(t−td)/τ), named for the striatal collaterals, with no gbar, τ or td given | not used: Table 6's kinetic gate is (`gap.str_gaba_form`) | ambiguous (contradicted), settled by rule |
| 3 | Bi-exponential kernel | §2.3: tp = td + τdτr/(τd−τr)·ln(τd/τr), f = 1/(e^(−(tp−td)/τd) − e^(−(tp−td)/τr)) | `biexp_peak_factor`, `biexp_kernel`; peak = gbar to 1e-5 in tests | match |
| 4 | Current form | Tables 2-10: I = g_x·(v − Esyn)·S | `network._assemble`: Isyn = Gsum·v − GE with G = g_x·S | match |
| 5 | Units of g_x·gbar_syn | §2.1 calls gbar_syn "the maximal synaptic conductance"; Appendix: "synaptic conductances in mS/cm2"; the tables multiply g_x (mS/cm2) by S (which carries gbar_syn) | literal product | **settled by cited work** (`cite.so2012_syn_units`): So, Kent & Grill 2012, the cited source of the GP/TH models, writes Isyn = gsyn·S·(v − Esyn) with gsyn in mS/cm2 and S a dimensionless gate, and its gsyn values equal Kumaravelu's g_x. So g_x is the conductance and gbar_syn a dimensionless amplitude: the literal product (default). `cand.syn_g_only` rejected. Where 0.3/0.43 come from stays open (`q.syn_units`) |
| 6 | Per-spike summation | kernels written for one spike at t − td; nothing on later spikes | linear superposition (`gap.spike_summation`) | **settled by cited work** (`cite.so2012_summation`): So et al. 2012 made the alpha synapse additive over spikes. `cand.summation_last` rejected |
| 7 | Per-connection summation | only the striatal GABA is normalised ("ggaba = 0.1/N", Table 6) | sum over inputs; Str 0.1/N with N = fan-in | match (interpretation `gap.input_summation`, `gap.str_gaba_n`) |
| 8 | Area / nS conversion | none: no cell areas or nS anywhere; Appendix gives every conductance per cm2 | none applied | match |
| 9 | Izhikevich input scaling | §2.1: dv/dt = 0.04v² + 5v + 140 − u − Iie − Ithco; Appendix: "currents in μA/cm2", capacitance 1 "for all cell models" | `cortex.advance`: synaptic and stimulus currents enter dv/dt directly (Cm = 1) | match |
| 10 | Capacitance (HH cells) | Appendix: 1 for all cell models (units printed μA/cm2, read μF/cm2) | `CM = 1.0` | match |
| 11 | Reversals | TH: El −70, ENa 50, EK −75, Et 0, Esyn −85; GP: El −65, ENa 55, EK −80, Et 0, ECa 120, Eahp −80; STN: El −60, ENa 60, EK −90, ECa Nernst; MSN: El −67, ENa 50, EK −100, Em −100, GABA −80; excitatory Esyn 0, inhibitory −85 (Tables 2-10) | `params.py` (each line cites its item) | match |
| 12 | Signs | every membrane equation subtracts ionic and synaptic currents and adds +Iapp (GP, TH) or +Idbs (STN) | `*.advance`, `fast.run_chunk` | match |
| 13 | Delays | §2.1 "All synaptic transmission delays are shown in Table 1"; Table 1 + Tables 3, 8, 10 for GPe-GPe (1), RS/FSI (1) | `SYNAPSES[*]["td"]`, delay buffer in steps of dt (all delays are multiples of 0.01 ms) | match; dStr-GPi 4 (Table 1) vs 5 (Table 4) settled by §2.1 (`gap.dstr_gpi_delay`) |
| 14 | TH→RS | Table 8: gthco 0.15, Esyn 0, gbar 0.43, τ 5, td 5.6, 1 TH → 1 RS | `th_rs` | match |
| 15 | RS→MSN | Table 6: gcostr 0.07 (PD direct 0.026), Esyn 0, gbar 0.43, τ 5, td 5.1, 1 RS → 1 MSN | `rs_dstr`, `rs_idstr` | match |
| 16 | FSI↔RS | Tables 8, 10: gie 0.2 / gei 0.1, gbar 0.43, τ 5, td 1, 4 random inputs | `fsi_rs`, `rs_fsi` | match |
| 17 | STN ICaK, d2 gates | Table 5 writes r_inf and d2_inf of vSTN; §2.3: ICaK "dependent upon the intracellular calcium concentration" | calcium reading (`gap.stn_ca_gates`, tested: isolated STN 5.3 vs 18.7 spikes/s, §2.3 says 2-10) | contradicted, settled; candidate `cand.stn_ca_voltage` |
| 18 | Kinetics prose vs tables | GPe-STN τr/τd 0.4/7.7 (Table 5) vs 1.1/7.8 (§2.3); STN-GPe AMPA 0.4/2.5 vs "identical to STN"; STN-GPi alpha τ 5 (Table 4) vs "identical to STN-GPe" (§2.4) | tables (`gap.*_kinetics`) | contradicted, settled; candidate `cand.prose_kinetics` |
| 19 | Stimulation units | §2.6, §3: 300 μA/cm2 for 0.3 ms, into STN (DBS) or each cortical neuron | `dbs.PulseTrain`; each pulse is exactly width/dt steps | match |
| 20 | Integration | §2: forward Euler, 0.01 ms | both backends; `fast.py` held to the NumPy path (`test_fast.py`) | match |

## Time step

§2 reports runs at 0.005 and 0.025 ms with the "model results (peak oscillatory frequencies)"
robust. That covers peak frequencies only, not rates or responses, so we keep 0.01 ms
everywhere; with the compiled path speed no longer needs a larger step.
