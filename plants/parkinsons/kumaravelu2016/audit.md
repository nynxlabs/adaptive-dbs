# Equation-by-equation audit (nov 6 2026)

> **in progress. a difference here may well be ours, not the paper's.**

We went through every synapse kernel, conductance, unit, sign and delay of the plant against the PMC author
manuscript (PMC4975943): the equations, Tables 1-11 and the text. Quotes are short; the
section is where to read the rest. "Code" names where the plant does it.

**We found no place where our code does something other than what we read in the paper.** That doesn't rule out that we
misread something. For rows 5 and 6 we also read So, Kent & Grill 2012 (PMC author manuscript), which the paper cites. Where
we could have read an item another way, the other way is an option in `params.py`, off by default.

| # | What | Paper | Code |
| --- | --- | --- | --- |
| 1 | Alpha kernel | §2.1, Tables 2-4, 6, 8, 10: S = gbar_syn·((t−td)/τ)·e^(−(t−td)/τ) | `synapses.alpha_kernel`, `KernelSet` (exact propagation; `test_kernel_propagation_matches_formula`) |
| 2 | Striatal GABA | Table 6: a kinetic gate driven by voltage | `striatum.py` |
| 3 | Bi-exponential kernel | §2.3: tp = td + τdτr/(τd−τr)·ln(τd/τr), f = 1/(e^(−(tp−td)/τd) − e^(−(tp−td)/τr)) | `biexp_peak_factor`, `biexp_kernel`; peak = gbar to 1e-5 in tests |
| 4 | Current form | Tables 2-10: I = g_x·(v − Esyn)·S | `network._assemble`: Isyn = Gsum·v − GE with G = g_x·S |
| 5 | Units of g_x·gbar_syn | Appendix A: "synaptic conductances in mS/cm2"; the tables multiply g_x by S, which carries gbar_syn | the product, as in So et al. 2012, where g is in mS/cm2 and S has no unit. Option: `candidate_syn_scale` |
| 6 | Several spikes at one synapse | we didn't find this stated | they add up, as in So et al. 2012. Option: `synapse_summation` |
| 7 | Several inputs to one cell | Table 6: striatal GABA has "ggaba = 0.1/N" | sum over inputs; 0.1/N for striatal GABA, with N = the number of inputs. Both are our reading |
| 8 | Area | Appendix A gives every conductance per cm2 | no conversion |
| 9 | Izhikevich input scaling | §2.1: dv/dt = 0.04v² + 5v + 140 − u − Iie − Ithco; Appendix A: "currents in μA/cm2" | `cortex.advance`: synaptic and stimulus currents enter dv/dt directly (Cm = 1) |
| 10 | Capacitance | Appendix A: 1 for all cell models | `CM = 1.0` μF/cm2 |
| 11 | Reversals | TH: El −70, ENa 50, EK −75, Et 0, Esyn −85; GP: El −65, ENa 55, EK −80, Et 0, ECa 120, Eahp −80; STN: El −60, ENa 60, EK −90, ECa Nernst; MSN: El −67, ENa 50, EK −100, Em −100, GABA −80; excitatory Esyn 0, inhibitory −85 (Tables 2-10) | `params.py` (each line cites its table) |
| 12 | Signs | every membrane equation subtracts ionic and synaptic currents and adds +Iapp (GP, TH) or +Idbs (STN) | `*.advance`, `fast.run_chunk` |
| 13 | Delays | §2.1: "All synaptic transmission delays are shown in Table 1"; Tables 3, 8, 10 for GPe-GPe (1) and RS/FSI (1) | `SYNAPSES[*]["td"]`, delay buffer in steps of dt (all delays are multiples of 0.01 ms) |
| 14 | TH→RS | Table 8: gthco 0.15, Esyn 0, gbar 0.43, τ 5, td 5.6, 1 TH → 1 RS | `th_rs` |
| 15 | RS→MSN | Table 6: gcostr 0.07 (PD direct 0.026), Esyn 0, gbar 0.43, τ 5, td 5.1, 1 RS → 1 MSN | `rs_dstr`, `rs_idstr` |
| 16 | FSI↔RS | Tables 8, 10: gie 0.2 / gei 0.1, gbar 0.43, τ 5, td 1, 4 random inputs | `fsi_rs`, `rs_fsi` |
| 17 | STN ICaK and d2 gates | §2.3: ICaK "dependent upon the intracellular calcium concentration"; constants in Table 5 | both gates follow [Ca]i. Option: `stn_ca_gates: "voltage"` |
| 18 | Synapse kinetics | Appendix A, Tables 3-5 | `params.py`. Option: `candidate_kinetics` |
| 19 | Stimulation units | §2.6, §3: 300 μA/cm2 for 0.3 ms, into STN (DBS) or each cortical neuron | `dbs.PulseTrain`; each pulse lasts width/dt steps |
| 20 | Integration | §2: forward Euler, 0.01 ms | all backends; `fast.py` held to the NumPy path (`test_fast.py`) |

## Time step

§2 reports runs at 0.005 and 0.025 ms, with robust "model results (peak oscillatory frequencies)". We keep 0.01 ms everywhere, since
we also compare rates and responses; with the compiled path speed no longer needs a larger step.
