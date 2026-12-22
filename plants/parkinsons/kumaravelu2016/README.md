# Kumaravelu, Brocker & Grill (2016) plant

A clean-room NumPy rebuild of the cortex-basal ganglia-thalamus network of Kumaravelu, Brocker &
Grill (2016), *J Comput Neurosci* 40:207, doi 10.1007/s10827-016-0593-9, built from the PMC
author manuscript (PMC4975943) only. Every parameter is a spec item in our pawtrace spec
(`kumaravelu2016`: `spec.yaml`, readable view `SPEC.md`) with its section, and every value we had
to choose is an entry in its ledger (`ledger.yaml`). Comments in the code name those ids.

**Status:** the model runs on three backends (NumPy reference, numba, JAX) held to one another
(`test_fast.py`, `test_jax.py`, `PARITY.md`). Results against the paper's figures are not
published yet.

## API

```python
from plants.parkinsons.kumaravelu2016 import build, simulate

plant = build({"state": "pd"}, seed=0)        # "healthy" | "pd"; other keys: params.DEFAULTS
out = plant.step(1000.0)                      # ms; no stimulation
out = plant.step(500.0, {"dbs": {"freq_hz": 130.0}})   # STN DBS, 300 uA/cm2, 0.3 ms pulses
out["spikes"]["gpi"]                          # {"t": ms, "net": network index, "cell": 0-9}
plant.reset()                                 # back to this seed's initial conditions

res = simulate({"state": "pd"}, seed=0, duration_ms=5000.0)   # skips a 500 ms transient
res["spike_times"]["stn"][0][3]               # spike times of STN cell 3, network 0
res["rates"]["gpe"]                           # (n_networks, 10) spikes/s
res["signal"]["gpi"]                          # population spike counts per 1 ms bin, for spectra
```

- `build(config, seed)`: `config` keys and defaults are in `params.DEFAULTS`. `n_networks`
  runs several independent networks side by side (each its own seed stream; one per trial or
  per DBS frequency) at a fraction of the cost of separate runs.
- `step(duration_ms, stim)`: `stim = {"dbs": X, "ctx": X}`. `X` is `None`, a pulse-train dict
  `{"freq_hz", "amp", "width_ms"}` (scalars, or one value per network), or an array of injected
  current per time step, shaped `(n_steps,)`, `(n_steps, B)` or `(n_steps, B, cells)`, for
  arbitrary controller waveforms. `"dbs"` goes to every STN cell; `"ctx"` to every RS and FSI
  cell. A pulse train keeps its phase across `step()` calls. With `record_v: True` the result
  also has membrane potentials every `record_every_ms`.
- `plant.set_synapse_g(name, value)` changes a synapse during a run, e.g. the NMDA block of
  Fig. 9C: `plant.set_synapse_g("rs_stn_nmda", 0.0)`.
- `analysis.py`: rates, multitaper spike spectra and spectrograms (1 s window, 0.1 s step,
  NW 3, 5 tapers), 7-35 Hz band power, PSTHs.
- `validate.py`: rates, spectra and a DBS frequency sweep in one run, for comparison with the
  paper's Fig. 6, 8 and 11E
  (`timeout 3600 uv run python -m plants.parkinsons.kumaravelu2016.validate --out runs/k16_validate.json`).

To pair the network with a controller, use `controlled.ControlledPlant(config, seed)`: the same
network behind the shared interface ([adapters/README.md](../../../adapters/README.md)). It reports
the GPi 7-35 Hz band power over the last 1 s, every 0.1 s, and accepts frequency, amplitude, pulse
width and on/off. The measure is the paper's; reading it online is our choice, and so are the
limits on what a controller may ask for.

Speed and backends. `backend: "numba"` (default, `fast.py`) and `backend: "numpy"` (the
reference path in `network.py`) run the same equations, parameters, update order and exact
kernel propagation. `test_fast.py` holds them together: identical spike times and every state
variable within 1e-8 after two `step()` calls (measured: 5e-11 mV), in the default and in
the `last` / `voltage` / healthy settings. Speed on our workstation: NumPy about 7 s of CPU per
network-second for one network (about 0.7 s each for ten side by side); numba with networks in
parallel (`threads`, default 8) about 0.17 s per network-second at 100 networks
(16.6 s per simulated second). `backend: "jax"` (`jaxnet.py`, optional: `uv sync --group gpu`) runs
the same integrator in JAX, networks on a batch axis, on the GPU (or `jax_platform: "cpu"`), in
float64 by default or `dtype: "float32"`; `test_jax.py` holds it to the NumPy path the same way,
and `PARITY.md` checks it in three pre-registered steps (`parity/`): (c), the 16-seed statistics,
passes in float64 and float32. The 0.025 ms step is not used: §2 calls results at 0.025 ms
robust only for "peak oscillatory frequencies".

## What's implemented

| Module | Contents | Spec items |
| --- | --- | --- |
| `params.py` | every constant, the healthy/PD table, defaults | all `parameter` items |
| `cortex.py` | Izhikevich RS and FSI | `rs.*`, `fsi.*` |
| `striatum.py` | MSN (dStr, idStr) and the collateral GABA gate | `msn.*`, `syn.str_str` |
| `stn.py` | STN (Otsuka-type: Na, K, A, L, T, Ca-K, Ca dynamics) | `stn.*` |
| `pallidum.py` | GPe and GPi | `gpe.*`, `gpi.*` |
| `thalamus.py` | TH | `th.*` |
| `synapses.py` | alpha and bi-exponential kernels with delays, exact propagation | `syn.*` |
| `network.py` | seeded wiring (paper or fully random), integrator, `Plant` | `conn.*`, `model.*`, `sim.*` |
| `dbs.py` | pulse trains for STN DBS and cortical pulses | `dbs.*`, `ctxstim.*` |
| `fast.py` | the compiled integrator (numba), held to the NumPy path | as `network.py` |
| `jaxnet.py` | the JAX integrator (GPU, batched), held to the NumPy path | as `network.py` |
| `controlled.py` | the network behind the shared `Plant` interface, for controllers | `out.band_power`, `out.spectrum` |
| `panels.py` | pawtrace panel contracts for the exit gates | `out.*`, `claim.*` |
| `analysis.py`, `run.py`, `validate.py` | outcome measures, `simulate()`, a comparison run | `out.*`, `psth.*` |

## Conventions and interpretations (ledger ids)

Where the manuscript is silent, ambiguous or contradicts itself, we chose a value and
recorded why. On dec 20 2026 the maintainers ruled on the 24 judgment calls the review form
listed, from the paper alone (a `ruling:` block on each ledger entry, with its reason and evidence);
every ruling keeps the existing default, and five are marked coin flips. The ones that matter most
for behaviour:

- `gap.spike_summation`: synaptic kernels superpose over all presynaptic spikes, as So, Kent &
  Grill 2012 made them ("additive synaptic effects"; `cite.so2012_summation`).
- `gap.stn_ca_gates`, `gap.stn_d2_gate`: Table 5 writes ICaK's `r` and the L-type `d2` gates
  as functions of voltage; §2.3 calls ICaK calcium-dependent. We use [Ca]i (an isolated STN
  cell then fires 5.3 spikes/s, inside the stated 2-10; the literal form gives 18.7).
  `stn_ca_gates: "voltage"` switches back. Open question `q.otsuka_ca_gates`.
- `gap.str_gaba_tau_i`: the MSN collateral decay `tau_i` has no value; 13 ms by convention
  (the cited McCarthy et al. 2011 SI was not reachable). Open question `q.str_gaba_tau_i`.
- `gap.stn_gp_uniform_range`, `gap.randomized_params`: only the means of the uniform
  STN-GPe/GPi conductances are printed; we use +/-50%. Open question `q.uniform_range`.
- `gap.deterministic_pattern`, `gap.gp_stn_receivers`: ring-neighbour wiring for the
  deterministic projections; 5 of 10 GPe and GPi cells get STN input (Fig. 1B's two groups).
- Contradictions settled by rule: synapse kinetics from the Appendix A tables over the prose
  (`gap.gpe_stn_kinetics`, `gap.stn_gpe_ampa_kinetics`, `gap.stn_gpi_kinetics`), delays from
  Table 1 because §2.1 says so (`gap.dstr_gpi_delay`), two cortical inputs per STN cell for
  NMDA as for AMPA (`gap.stn_nmda_fan_in`), the Table 6 kinetic gate for striatal GABA
  (`gap.str_gaba_form`).
- Numerical conventions: initial conditions (-65 mV +/-5 mV jitter, gates at steady state;
  `gap.initial_conditions`), spike detection at an upward -20 mV crossing
  (`gap.spike_detection`), 500 ms transient (`gap.transient`), no noise (`gap.noise`),
  monophasic DBS pulses on all STN cells at once (`gap.dbs_waveform`).

## Exit gates (pawtrace panels)

"Matches the paper" means these gates pass. They were committed before any candidate run
(`papers/kumaravelu2016/panels/`); each gate's `why` names the manuscript sentence or figure
reading it rests on. Run: `timeout 1800 uv run pawtrace run fig6-rates [--config <name>]`
(10 networks per condition, 10 s each after 500 ms, seed 2016; Fig. 8 reuses the Fig. 6 runs).

| Panel | Gates | Grounding |
| --- | --- | --- |
| `fig6-rates` (13) | Str/STN/GPe/GPi level, healthy and PD, within 1.5 (Str) or 3 spikes/s of the Fig. 6 model bars; PD vs healthy direction for each population; every BG rate < 40 | §3.5 directions, §5.2 bound, Fig. 6 by eye (`digitization/fig6/`) |
| `fig8-beta` (9) | PD 13-30 Hz power > healthy (STN, GPe, GPi); PD 17-23 Hz power above both 13-15 and 25-28 Hz flanks | §4.1, Fig. 9 "20Hz"; the paper's tapers give a +/-3 Hz bandwidth |
| `fig11e-dbs` (10) | 10, 20, 35 Hz within 75-125 % of PD; 50 Hz within 25-65 %; 50 > 80 > 130 Hz; 130 Hz <= 30 %; 155 and 180 Hz <= 25 % and within 10 points; 130 Hz < 20 Hz | §4.3 windows, Fig. 11E by eye (`digitization/fig11e/`) |

Two gates were tightened on nov 6 2026 (stricter only, the maintainers' OK; history in each gate):
`level_healthy_Str` now needs 0.5-2.5 spikes/s, and Fig. 8 has two STN floors (>= 5.5 healthy,
>= 9.0 PD, half of the Fig. 6 bars) that its three STN spectral gates now depend on.

Gate results: not published yet.

## Tests

`uv run pytest -q` runs the fast tests (formulas, wiring, determinism, the three backends against
one another, smoke). The slow checks of qualitative claims the paper states (`test_paper_claims.py`),
`timeout 1800 uv run pytest -m slow plants/parkinsons/kumaravelu2016`, take a few minutes.

## Not done yet

- PSTH protocol panels (Figs. 2-5, 12), the Fig. 8D-I robustness runs, the Fig. 9C-D NMDA
  block, and the Fig. 10 per-neuron DBS rates.
- No labelled candidate is adopted; that needs the maintainers. The open questions
  (`q.alpha_scale`, `q.spike_summation`, `q.uniform_range`, `q.otsuka_ca_gates`,
  `q.str_gaba_tau_i`) are the next step.
