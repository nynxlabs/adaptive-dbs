# JAX backend parity: the GPU plant against our paper-only build

`backend: "jax"` runs the same paper-only plant as the NumPy reference path (`network.py`) and the
numba path (`fast.py`): the same equations, parameters, wiring, initial conditions, forward-Euler
update order and exact kernel propagation, written in JAX so that many networks run in lockstep on
a GPU. The builder is shared: `build()` makes the wiring, conductances and initial state for every
backend, so a seed gives the same network on each, and only the integrator differs. The maintainers'
rulings of dec 20 2026 on the 24 judgment calls (ledger `ruling:` blocks) are the default config;
the labelled candidates stay config flags, off by default.

We trust the JAX backend only as far as it matches the reference, checked in three steps, the
approach of the Fleming 2020 twin (`extras/fleming2020/twin/PARITY.md`). § Pre-registration was
written and committed before any parity run and isn't edited after; results go in § Results.

## Pre-registration (dec 20 2026, before any parity run)

### (a) Each piece alone

Each cell model (RS, FSI, dStr MSN, idStr MSN, STN, GPe, GPi, TH) and each synapse kernel (alpha,
bi-exponential, the MSN GABA gate) is driven through the JAX backend's own update functions and the
NumPy reference's, float64 on the CPU, for 1 s at dt = 0.01 ms from the build's initial state.

- Cell cases: no input; a step current at two amplitudes fixed in the harness before its first run
  (one below and one above that cell's firing threshold; for STN a hyperpolarising step and its
  rebound); for STN, 130 Hz DBS pulses (300 uA/cm2, 0.3 ms); for RS and FSI, 1 Hz cortical pulses.
- Kernel cases: a regular 20 Hz presynaptic train and a burst of 5 spikes at 200 Hz, through each
  kernel type with each delay the tables use; the GABA gate driven by a recorded MSN voltage trace.
- **Bound:** max |dv| <= 1e-6 mV over every trace, every gate and synaptic S within 1e-9 (absolute),
  and identical spike step indices.

### (b) The whole network, same seed

One network (seed 2016, stream 0), 3 s from t = 0, in four conditions: healthy; PD; PD with 130 Hz
DBS; healthy with 1 Hz cortical pulses. JAX float64 on the CPU and on the GPU, each against the
NumPy reference. Every spike is dumped.

- **Divergence time** t_div: the earliest spike, in any population, with no partner in the other run
  (same population and cell, |dt| <= 0.01 ms). A run pair with no such spike has t_div = 3 s.
- **Chaos floor:** t_div between the NumPy reference and itself with GPe cell 0's voltage shifted by
  1e-10 mV, and by 1e-6 mV, at t = 0.
- **Pass:** in every condition, t_div(JAX, NumPy) >= t_div(NumPy, NumPy + 1e-6 mV). We report it
  against the 1e-10 mV floor too, and max |dv| over the window before t_div.

### (c) Statistics over seeds

- **Runs:** the panels' protocol (`panels.py`): 500 ms transient, then 10 s analysed, base seed 2016,
  networks = seed streams 0..15 (n = 16 per side), in four conditions: healthy; PD; PD with 20 Hz
  DBS; PD with 130 Hz DBS. Reference: the numba backend (held to the NumPy path by `test_fast.py`).
  Judged: JAX float64 on the GPU. The builder is shared, so both sides simulate the same 16 networks;
  the test still treats them as independent samples (Welch), which is the conservative choice. Paired
  differences are reported as secondary.
- **Primary metrics**, per network and condition:
  1. mean firing rate (spikes/s per neuron) of Str (all 20 MSNs, `gap.str_rate_pooling`), STN, GPe,
     GPi, TH and RS;
  2. healthy and PD only: 13-30 Hz power of the STN, GPe and GPi spectra (mean of per-neuron
     multitaper spectra, `analysis.py`, `gap.spectrum_pooling`);
  3. PD, PD + 20 Hz, PD + 130 Hz: GPi 7-35 Hz band power (`analysis.band_power`).
- **Test:** Delta = mean(JAX) - mean(reference) with a Welch 90 % confidence interval (two one-sided
  tests at alpha = 0.05). Equivalent when the whole interval lies inside +-delta:
  - rates: delta = max(10 % of the reference mean, 1.0 spikes/s);
  - band powers: delta = max(15 % of the reference mean for that condition, 5 % of the reference PD
    mean of the same population and band, 1e-9).
  When both sides have zero variance, the interval is the point Delta.
- **Verdict:** (c) passes when every primary metric is equivalent. A metric whose interval contains 0
  but crosses delta is inconclusive (more seeds needed), not a pass; one whose interval excludes 0 and
  crosses delta is a fail.
- **float32**, on the GPU, is judged by the same test on the same runs and reported. float64 stays the
  default whatever it shows; a float32 pass makes it eligible for a held-out judgment (base seed
  2017, streams 0..15, nothing tuned on it), written up before that runs.

### Amendment (dec 20 2026, the maintainers' choice; written after (a) and (b) failed, before (c) or any run under it)

**What the design got wrong.** It held the JAX backend to NumPy below NumPy's own round-off. In
(a), STN's hyperpolarising rebound amplifies round-off past the 1e-9 gate bound for any two
implementations that aren't bit-identical: NumPy against itself with v moved by one ulp already
reaches 2.0e-9. In (b), the healthy network is chaotic under continuous round-off differences,
which a single kick at t = 0 doesn't measure: numba against NumPy, an implementation the project
already trusts (`test_fast.py`), diverges at about 1.1 s while the kick floors say 3 s.

**The verdicts above stand:** (a) and (b) fail as pre-registered, and § Results says so. The
amended checks below were chosen after seeing (a) and (b) data, so they're post-hoc: a pass under
them is reported as a post-hoc pass, never as the pre-registered one.

- **(a), amended:** per case, the floor is the larger of numba vs NumPy and NumPy vs NumPy with
  every initial v moved by one ulp (same drive, same measures). Pass when spike step indices are
  identical and max |dv| <= max(1e-6 mV, 10 x the case's |dv| floor) and every gate and S within
  max(1e-9, 10 x the case's gate floor). The factor 10 allows for a separate implementation with its
  own exp and log.
- **(b), amended:** the floor adds t_div(numba, NumPy), measured in the same run. Pass when, in every
  condition, t_div(JAX, NumPy) >= 0.75 x t_div(numba, NumPy) (the kick floors are still reported).
  At the measured growth (round-off differences up 1e3 every 0.2-0.4 s) 0.75 x leaves about one
  decade of round-off.
- **(c) is unchanged** and stays the decisive test.

### After parity: the gates (reported, decide nothing here)

With (a)-(c) passing, the JAX float64 backend scores the three exit-gate panels (`fig6-rates`,
`fig8-beta`, `fig11e-dbs`, the panels' own seeds and protocol) for the default and each labelled
candidate (`cand.alpha_no_tau`, `cand.alpha_peak_norm`, `cand.prose_kinetics`,
`cand.stn_ca_voltage`, `cand.fig6_ctx_protocol`). The fig6 and fig11e references are the agent's
by-eye readings, which no maintainer has reviewed yet; every score from them is labelled
**unreviewed**, and none of them can adopt a candidate or freeze a stage.

### Held-out float32 judgment (dec 20 2026, the maintainers' choice; written before any of its runs)

float32 passed (c) on seeds 2016/0..15, which § (c) says makes it eligible for a held-out judgment.

- **Set:** base seed 2017, streams 0..15 (n = 16 per side). No run of any backend on base seed 2017
  exists before this, and nothing in the JAX backend is tuned on it.
- **Runs, metrics, test, deltas, verdict rules:** those of (c), unchanged: the four conditions, 500 ms
  transient, 10 s analysed, the 33 primary metrics, Welch 90 % CI inside +-delta. Reference: numba.
  Judged: JAX float32 on the GPU, once, at the commit its run record names (run records kept privately).
- **What a pass means:** float32 has matched the reference on data it never saw. It is reported;
  whether float32 then serves screens and sweeps is the maintainers' call, and float64 stays the
  default either way. A fail or inconclusive leaves float64 the only judged precision.

## Results

Scripts: `parity/a_pieces.py`, `parity/b_network.py`, `parity/c_stats.py`, `parity/speed.py`; JSON in
`runs/k16_parity/` (gitignored). Runs of dec 20 2026, JAX 0.12.1, RTX 3070.

**Status (dec 20 2026).**
- **(a) and (b) fail as pre-registered**, in cases where the numba backend (already held to the
  NumPy path) misses the same bounds; the bounds sat below the reference's own round-off spread.
- **Under the post-hoc amendment** (§ Amendment, written after (a) and (b) failed and before (c)),
  (a) passes 66 of 66 cases and (b) passes on the CPU and the GPU. Post-hoc: these passes don't
  replace the pre-registered verdicts.
- **(c), unchanged from the pre-registration, passes:** JAX float64 on the GPU is equivalent to the
  numba reference on all 33 primary metrics. float32 also passes all 33, so it is eligible for the
  held-out judgment; float64 stays the default.
- The (a) and (b) reruns under the amendment ran from uncommitted harness edits that were committed
  right after; (c) ran from a clean tree (run records kept privately).

### (a) Each piece alone: FAIL, 65 of 66 cases

The first run passed 64 of 66. FSI under a +10 uA/cm2 step put a spike one
step apart at 378 ms. The cause was XLA's CPU backend fusing a*b + c into one rounding (FMA), so one
Izhikevich step differed bitwise from NumPy in about 5 % of cells and the difference grew. Since
the fix, the CPU path caps XLA at AVX (no FMA). After that fix the cortex traces are bit-identical to
NumPy over 1 s (max |dv| = 0, 820 FSI spikes), and every kernel S is bit-identical too. The second run:

- passing cells (32 of 33): max |dv| <= 1.9e-8 mV (STN, no input), max |dgate| <= 2.4e-10, spike step
  indices identical everywhere; all 32 kernel cases (16 synapse types x 20 Hz train and 5-spike
  200 Hz burst): max |dS| = 0; the MSN GABA gate on a recorded MSN voltage: 8.6e-15; both pulse
  trains (130 Hz DBS, 1 Hz cortical) identical to `dbs.PulseTrain` over 1 s;
- **failing case: STN, -30 uA/cm2 hyperpolarising step (100-700 ms) and its rebound.** Spike steps
  are identical (342 spikes) and max |dv| is 9.9e-7 mV, inside 1e-6, but the gates reach 7.5e-9
  (h, at 939 ms, growing from 1e-12 at 784 ms), over the 1e-9 bound.

What's in the way: on this case the bound is below the reference's own round-off floor. The NumPy
path against itself, with every initial v moved by one ulp, gives max |dgate| 2.0e-9 and max |dv|
3.0e-7. The numba path against NumPy on the same drive (through the network with every synapse
off) gives max |dv| 4.3e-7. The rebound amplifies round-off, and XLA's exp/log are not NumPy's, so
no implementation that isn't bit-identical to NumPy can reach 1e-9 there.

Step amplitudes, fixed before the first run: RS/FSI +2 / +10; MSN +0.5 / +8 (both states); STN -10
/ -30 hyperpolarising; GPe/GPi -3 / +3 (on top of Iapp 3); TH -1.2 / +1 (on top of Iapp 1.2).
The spike counts fit the intent: no spikes under the "below" steps of RS, FSI and MSN; GPe, GPi
and TH "below" counts match their tonic rate outside the step window alone. STN fires on its
own. Izhikevich u is judged with the voltage bound (it is in mV).

### (b) The whole network, same seed: FAIL (healthy conditions), CPU and GPU

| condition | JAX CPU t_div | JAX GPU t_div | floor 1e-10 mV | floor 1e-6 mV | max \|dv\| before t_div (CPU / GPU) |
|---|---|---|---|---|---|
| healthy | 982 ms | 1026 ms | 3000 | 3000 | 48 / 21 mV |
| PD | 3000 | 3000 | 3000 | 3000 | 4.0e-10 / 2.9e-10 mV |
| PD + 130 Hz DBS | 3000 | 3000 | 3000 | 3000 | 1.6e-7 / 1.7e-7 mV |
| healthy + 1 Hz CTX | 995 ms | 895 ms | 3000 | 3000 | 21 / 48 mV |

What's in the way: in the healthy network a one-off kick to GPe cell 0 does not show how fast
continuous round-off differences grow, so the floor (3000 ms) is out of reach for any two correct
implementations. Pairwise t_div on the CPU (diagnostic, same protocol):

| condition | numba vs NumPy | JAX vs numba | JAX vs NumPy |
|---|---|---|---|
| healthy | 1091 ms | 982 ms | 982 ms |
| PD | 3000 | 3000 | 3000 |
| PD + 130 Hz DBS | 3000 | 3000 | 3000 |
| healthy + 1 Hz CTX | 834 ms | 834 ms | 995 ms |

Numba and NumPy differ by more than 1e-9 mV from 164 ms, 1e-6 mV from 328 ms and 1e-3 mV from 796
ms (healthy): exponential growth of order 10^3 per 0.2-0.4 s. JAX sits as close to each reference as
they sit to each other. In both PD conditions all three agree for the whole 3 s.

### (a) and (b) under the post-hoc amendment: pass

- **(a):** 66 of 66. The one pre-registered failure, STN under a -30 uA/cm2 step and its rebound,
  has a floor of 4.3e-7 mV (numba vs NumPy) and 2.9e-9 in the gates; JAX reaches 9.9e-7 mV and
  7.5e-9, inside 10 x the floor, with all 342 spike steps identical. (NumPy against itself with
  v + 1 ulp: 3.0e-7 mV, 2.0e-9.)
- **(b):** t_div(numba, NumPy) is 1091 ms (healthy), 834 ms (healthy + 1 Hz CTX) and 3000 ms (PD,
  PD + DBS). JAX against NumPy: healthy 982 (CPU) / 1026 (GPU), healthy + CTX 995 / 895, PD and
  PD + DBS 3000 / 3000. The thresholds are 0.75 x numba's: 819 and 625 ms. Pass on both devices.

### (c) Statistics over seeds: pass (float64 and float32)

`parity/c_stats.py` (run records kept privately), 16 networks per side (base seed 2016, streams 0..15), 500 ms
transient, 10 s analysed. Reference: numba. Judged: JAX float64 on the GPU; float32 reported.

**Verdict: float64 33 of 33 equivalent, float32 33 of 33 equivalent; no inconclusive, no fail.**

In every network, on both sides, cortex and striatum are silent, and so is the STN without DBS. So 12 of the 33
metrics compare 0 with 0 and say nothing about the backend. In PD without DBS every network gives the same values on both sides.
In the healthy state, where the two sides do drift apart (float64):

| metric | reference | JAX | Delta [90 % CI] | delta |
|---|---|---|---|---|
| GPe rate (spikes/s) | 71.70 | 71.70 | 0 | 7.17 |
| GPi rate | 35.15 | 35.12 | -0.036 [-0.099, 0.028] | 3.52 |
| TH rate | 35.06 | 35.07 | +0.006 [-0.028, 0.039] | 3.51 |
| GPe 13-30 Hz power | 2.013 | 2.013 | 0 | 0.302 |
| GPi 13-30 Hz power | 113.8 | 111.7 | -2.04 [-9.09, 5.01] | 17.1 |

The values with DBS aren't published yet. Paired differences, the secondary readout, are in `runs/k16_parity/c_stats.json`.

**What this shows.** The JAX backend is the same plant as our numba and NumPy builds, statistically.
It is not a comparison with the paper. A labelled candidate gets its own (c)-style check before its
JAX numbers are used for anything beyond a screen.

### Held-out float32 judgment: pass

Run once as pre-registered (base seed 2017, streams 0..15, reference numba). **JAX float32 on the
GPU: 33 of 33 metrics equivalent, none inconclusive or failed.** float32 has matched the reference
on data it never saw.

**The maintainers' ruling (Dec 21 2026):** float32 for GPU screens and sweeps, float64 for anything
frozen or published. float64 stays the code's default. The float32 checks covered the default
configuration, so a setting that changes the dynamics a lot gets a short float32-against-float64
check first.

**The seed_streams fix.** (c) and the held-out judgment ran before the fix that makes `seed_streams`
repeat the same networks: their PD + DBS networks were not the same networks as their PD ones. Both
backends shared the builder, so the backend-against-backend comparisons are unaffected.

### Speed

`parity/speed.py` (run records kept privately), RTX 3070, 1 s of simulated time after a compile/warm-up run.
Network-seconds simulated per wall-second:

| batch | numba (2 CPU threads) | JAX f64, GPU | JAX f32, GPU |
|---|---|---|---|
| 1 | 1.57 | 0.19 | 0.52 |
| 16 | 2.37 | 1.65 | 5.63 |
| 100 | 2.48 | 9.77 | 26.5 |
| 1000 | 2.27 | 34.7 | 99.3 |

The numba column is pessimistic: our job queue's GPU lane capped the job at 2 CPU threads beside another
job, where the README's 8-thread figure is about 5.9 at 100 networks. Against that, JAX float64 at
1000 networks is about 6x faster, float32 about 17x. JAX pays off only in batches; a single network
is slower than numba.

### After parity: the gates

On the checks that rest on the paper's text, the JAX backend scores the default the same as numba does:
5 of 14 ([README.md](README.md#scores-so-far)). The checks that use values read off Figs. 6 and 11E aren't published yet.
