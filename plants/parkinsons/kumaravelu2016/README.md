# Kumaravelu, Brocker & Grill (2016) plant

> **in progress. a difference here may well be ours, not the paper's.**

A clean-room NumPy rebuild of the cortex-basal ganglia-thalamus network of Kumaravelu, Brocker &
Grill (2016), *J Comput Neurosci* 40:207, doi 10.1007/s10827-016-0593-9, built from the PMC
author manuscript (PMC4975943) only. Comments in the code name the section, table or figure each
parameter comes from, and say so where the paper gives no value and we chose one.

**State: being checked.** Going off the paper, we pass [5 of the 14 checks](#scores-so-far) that rest on its text. In our build, cortex and
striatum stay silent, and we're still working on that. Ten more checks each for Figs. 6 and 11E wait for a person to check values read off those
plots, so they're left out here.

The model runs on three backends (NumPy reference, numba, JAX) held to one another (`test_fast.py`, `test_jax.py`, [PARITY.md](PARITY.md)).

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
passes in float64 and float32. We use the paper's 0.01 ms step.

## What's implemented

| Module | Contents | Paper |
| --- | --- | --- |
| `params.py` | every constant, the healthy/PD table, defaults | Tables 1-11 |
| `cortex.py` | Izhikevich RS and FSI | §2.1, Tables 7 and 9 |
| `striatum.py` | MSN (dStr, idStr) and the collateral GABA gate | §2.2, Table 6 |
| `stn.py` | STN (Otsuka-type: Na, K, A, L, T, Ca-K, Ca dynamics) | §2.3, Table 5 |
| `pallidum.py` | GPe and GPi | §2.4, Tables 3-4 |
| `thalamus.py` | TH | §2.5, Table 2 |
| `synapses.py` | alpha and bi-exponential kernels with delays, exact propagation | §2.1-2.3, Tables 1-10 |
| `network.py` | seeded wiring (paper or fully random), integrator, `Plant` | §2, Fig. 1 |
| `dbs.py` | pulse trains for STN DBS and cortical pulses | §2.6, §3 |
| `fast.py` | the compiled integrator (numba), held to the NumPy path | as `network.py` |
| `jaxnet.py` | the JAX integrator (GPU, batched), held to the NumPy path | as `network.py` |
| `controlled.py` | the network behind the shared `Plant` interface, for controllers | §2.7 |
| `panels.py` | the runs behind the checks | Fig. 6, 8, 11E |
| `analysis.py`, `run.py`, `validate.py` | outcome measures, `simulate()`, a comparison run | §2.7, §3 |

## What we chose

Where we didn't find something in the paper, or had to pick one way to read it, we wrote down our choice. On dec 20 2026 the maintainers went
through all 24 of these choices, from the paper alone, and kept every default. Five were close calls. The ones that matter most for
behaviour:

- **Several spikes at one synapse** add up, as So, Kent & Grill 2012 made them ("additive synaptic effects").
- **STN calcium gates:** the `r` gate of ICaK follows [Ca]i (§2.3), and so does the `d2` gate of the L-type current (our reading). An
  isolated STN cell then fires 5.3 spikes/s, inside the stated 2-10. `stn_ca_gates: "voltage"` is the other option.
- **Striatal GABA:** the kinetic gate of Table 6. We didn't find its decay `tau_i`, and use 13 ms by convention.
- **Uniform conductances** (STN to GPe and GPi): the means are in Tables 3-4. We didn't find the range, and use +/-50%.
- **Wiring:** ring neighbours for the deterministic projections; 5 of 10 GPe and GPi cells get STN input (Fig. 1B's two groups).
- **Synapses:** kinetics from the Appendix A tables, delays from Table 1, and two cortical inputs per STN cell, for NMDA as for AMPA (§2.3).
- **Numerics:** we start at -65 mV +/-5 mV with the gates at steady state, count a spike at an upward -20 mV crossing, skip the first 500 ms,
  add no noise, and give monophasic DBS pulses to all STN cells at once.

## Scores so far

**We pass 5 of 14 checks.** They come from sentences in the paper's text. We wrote them after a first look at the default settings, and before
trying any others. Each state is ten networks of 10 s after the first 500 ms, from seed 2016, in double precision. A spectrum is the mean over single cells. Near 20 Hz means 17-23
Hz, and it has to beat both 13-15 and 25-28 Hz; those bands are our choice.

| Check | Healthy | PD | |
| --- | --- | --- | --- |
| striatum fires more in PD (§3.5) | 0.0 spikes/s | 0.0 | missed |
| STN fires more in PD (§3.5) | 0.0 | 0.0 | missed |
| GPe fires less in PD (§3.5) | 71.7 | 58.8 | passed |
| GPi fires more in PD (§3.5) | 35.2 | 58.7 | passed |
| STN, GPe and GPi all stay below 40 spikes/s (§5.2) | up to 71.7 | up to 58.8 | missed |
| GPe has more 13-30 Hz power in PD (§4.1) | 0.12 | 0.17 | passed |
| GPi has more 13-30 Hz power in PD (§4.1) | 7.1 | 0.17 | missed |

| Check, in PD (§4.1) | 17-23 Hz | Other band | |
| --- | --- | --- | --- |
| GPe peak near 20 Hz, against 13-15 Hz | 0.155 | 0.124 | passed |
| GPe peak near 20 Hz, against 25-28 Hz | 0.155 | 0.202 | missed |
| GPi peak near 20 Hz, against 13-15 Hz | 0.158 | 0.124 | passed |
| GPi peak near 20 Hz, against 25-28 Hz | 0.158 | 0.206 | missed |

The last three ask the same of the STN's spectrum. Our STN is silent, so all three are missed. (After a first run we made this stricter: the
STN's spectrum only counts if the STN fires.)

**The spectrum passes say little.** In PD our GPe and GPi fire steadily at about 59 spikes/s, with very little power below 35 Hz. What's there
only climbs with frequency, so 17-23 Hz beats 13-15 Hz without a peak.

**What else we see:**

- Our cortex doesn't fire by itself, in either state. The thalamus fires 35 spikes/s (healthy) and 29 (PD), in a separate 5 s run.
- Every DBS pulse sets off one spike in each STN cell, as the text says (§2.6), at the six rates we tried from 10 to 180 Hz.
- The ten networks hardly differ, so we don't expect more seeds to change this.

**With other settings.** We changed one thing at a time and scored the first 11 checks. None of these is the default.

| Setting | Checks passed, of 11 |
| --- | --- |
| as above | 5 |
| the paper's 1 Hz cortical pulses (§3) during the runs | 7 |
| five other changes | 3 to 5 |
| one more change | 10 |

- **With the pulses,** the STN fires 0.6 spikes/s (healthy) and 1.0 (PD). The striatum stays silent.
- **One change brings us much closer, but partly for the wrong reason.** The healthy striatum, STN and GPi are silent with it, so "more in PD" is
  easy to pass. In PD the striatum and STN fire a little (0.7 and 3.3 spikes/s). It ran on the JAX backend.

This prints the rates and spectra behind the checks, in under two minutes:

```bash
uv run python -c "
from plants.parkinsons.kumaravelu2016.panels import fig8_spectra
for name, s in fig8_spectra({}, seed=2016).items():
    print(name, *zip(s['x'], s['y']))"
```

For the cortical pulses, use `{'ctx_hz': 1.0}`.

## Tests

`uv run pytest -q` runs the fast tests (formulas, wiring, determinism, the three backends against
one another, smoke). Two slow checks, that GPe falls and GPi rises in PD (`test_paper_claims.py`),
`timeout 1800 uv run pytest -m slow plants/parkinsons/kumaravelu2016`, take a few minutes. They're the two rate checks we pass.

## Not done yet

- Checks against Figs. 6 and 11E, once the values read off them have been checked.
- PSTH protocol panels (Figs. 2-5, 12), the Fig. 8D-I robustness runs, the Fig. 9C-D NMDA
  block, and the Fig. 10 per-neuron DBS rates.
- Getting our cortex and striatum to fire. If you have an idea, we'd love to hear it.
