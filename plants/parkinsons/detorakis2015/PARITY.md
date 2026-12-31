# JAX backend parity: `jaxfield.py` against the NumPy reference

**In progress. A difference here may well be ours, not the paper's.**

`build(backend="jax")` runs the same delayed neural field as the NumPy reference (`model.py`): the kernels,
delays, light gain and initial history come from the reference's own functions, and only the
forward-Euler loop is rewritten in JAX, so that many seeds and settings run at once on a CPU or a
consumer GPU. The NumPy version is unchanged, stays the default, and is what the JAX one is judged against.
This is a check of one of our implementations against another, our GPU version against our own CPU code. It says
nothing about how well either matches the paper.

**Status (dec 25 2026): the pre-registered parity checks pass**, in float64 and float32 (§ Results). NumPy stays
the default and the reference.

## Pre-registration (dec 24 2026, before any parity run)

Script: `parity/check.py`. Question: does the JAX backend give the reference's results, lane by lane
when both get the same noise, and in distribution when they don't?

Conditions, all 1 s at dt = 1 ms with the default (paper-only) settings and noise, stimulation from 500 ms:

| Condition | Settings | Controller |
| --- | --- | --- |
| `open` | default | none |
| `open_slow` | c1 and c2 x 0.65 (the slow-axon corner of the paper's protocol A) | none |
| `kc2` | default | per node, k_c = 2 (protocol B) |
| `single_kc6.5` | default | one light source, k_c = 6.5 (protocol D) |
| `kc6_T7` | default | per node, k_c = 6, measured 7 ms late (protocol E) |

The reference uses `FieldProportional`; the JAX side the same law as a hook (`parity/common.py`).

### (a) Same noise, lane by lane

JAX float64 with `rng="numpy"`, on the CPU and on the GPU, against the reference with the same seed (5002, 8
lanes) in all five conditions, every node and step. A sixth case, `settings`, gives each of 32 lanes
its own K12, K21, K22, c1 and c2 in one batch, each scaled by an independent factor in 1 +- 0.35 (generator
seed 5600), with noise seeds 5012 to 5043 and no stimulation.

- **Metric:** the largest |difference| in z1 or z2 (spk/s) over all steps, lanes and nodes of a case.
- **Floor:** the same measure between the reference and itself with every new state moved one ulp up
  or down at random. (The Kumaravelu parity bounds sat below the reference's own round-off, so this one is
  measured in the same run.)
- **Pass:** in every case, on both devices, metric <= max(1e-6 spk/s, 10 x that case's floor). One run.

### (b) Independent noise, statistics over seeds

JAX with `rng="jax"` (its own noise, drawn on the device) against the reference with NumPy noise, 64 lanes
per side and condition, seed 5000 on both sides. The two generators share no numbers, so the sides
are independent samples.

- **Metrics per lane**, from each population's spatial mean: mean and half peak-to-peak over [600, 1000) ms;
  without stimulation, the main harmonic over [500, 1000) ms (arg-max of the zero-padded spectrum, as
  `adapters/detorakis2015_panels.py` measures it).

- **Test:** Delta = mean(JAX) - mean(NumPy) over lanes, with a Welch 90 % interval (two one-sided tests at
  alpha = 0.05). The margin is a share of the reference mean with an absolute floor:
  means 2 % and half peak-to-peak 5 % (each at least 0.5 spk/s); main harmonic 0.25 Hz.
  We chose the margins before running anything, as differences too small to matter to a controller
  comparison; they don't come from the paper.
- **Per metric:** equivalent when the whole interval lies inside +-margin; inconclusive when it
  crosses the margin but holds 0; fail when it crosses the margin and excludes 0, or any value isn't
  finite.
- **Verdict:** pass when every metric is equivalent; fail when any metric fails; otherwise
  inconclusive.
- **Stop rule:** one run. Only if it is inconclusive, one extension with 192 lanes per side on seed 5001, judged on its own lanes
  alone by the same rules. Whatever that says is final: no further seeds, no changed margins.
- **Two judgments:** float64 on the GPU decides whether the backend is trusted. float32 on the GPU is
  judged by the same rules and reported separately; a pass makes it eligible for screens and sweeps if
  the maintainers say so, and float64 stays the default either way.

### (c) Speed

Reported, no pass criterion. 1 s of simulated time with noise (JAX draws its own), at 1, 16, 256 and 4096 lanes for NumPy and for JAX
float64 on the CPU; also at 65536 on the GPU, in float64 with one setting, float64 mixed and float32 mixed. Each case runs twice and the second run is timed, results back on the host
included. "Mixed" gives every lane its own settings (the 32 of (a), repeated), which is what sweeps
do and costs more than one shared setting. The figure is simulated lane-seconds per wall-second.

## What has been checked (wiring, not parity)

`test_jax.py`, float64 on the CPU, skipped without jax:

- one step from a random history, state and stimulation in eight different settings: within 1e-10 spk/s
  at every node;
- 300 ms with those settings and their own seeds in one batch, stimulated per node: within 1e-7 spk/s
  at every node and step;
- 200 ms in the panels' layout (one seed for all lanes, own couplings and light gain): within 1e-7;
- the control hook against `FieldProportional` for 300 ms: per node, per node measured late, and one
  light source: within 1e-7;
- a lane runs the same alone or in a batch, for any chunk length and recording interval;
- the noise every node really got, read back from the states with the couplings off: the reference's
  numbers with NumPy noise; with device noise, the right spread in each population, and draws independent
  between populations, nodes, lanes and steps (added dec 25, after the runs below);
- float32 with the reference's noise, 1 s, two settings: within 2e-3 spk/s at every node and step (added
  dec 25, likewise).

`parity/test_check.py` (slow) runs every part of `parity/check.py` in its `--smoke` mode, three lanes on
used-up seeds. It shows that the script runs. Its verdicts mean nothing and aren't reported.

## Results

Run dec 25 2026, once each, from a clean tree, JAX 0.12.1, RTX 3070, 4 CPU threads. The code came to this repository
after the runs, so its history here doesn't show the rules being committed first. Since the runs, the NumPy
reference, the backend and `parity/check.py` have changed only in comments, docstrings and one import path.

**What changed after the pre-registration.** The code changed once after these runs were pre-registered, before
any of them:

- **Device seeds:** the device noise keys of all seeds are made in one call instead of one
  by one, and a backend that draws its noise on the device no longer builds NumPy generators it never uses. A test checks that the keys are the same.
- **What the speed run times:** the plant is no longer reset between the warm-up call and the timed one, so
  setting up the noise isn't timed. The timed call carries on from where the first one ended.

The conditions, seeds, metrics, margins and stop rule didn't change, then or later.

**Verdict: (a) passes; (b) passes in float64, and in float32 too. No extension was needed.** So the
float64 backend is trusted to stand in for the reference within the conditions checked. float32 is eligible for screens and
sweeps, which is the maintainers' call. This compares our two implementations with each other, not
with the paper.

### (a) Same noise: pass (16 s)

Largest difference from the reference, spk/s. The bound was 1e-6 in every case.

| Case | CPU | GPU | One-ulp floor | |
| --- | --- | --- | --- | --- |
| `open` | 1.7e-13 | 1.6e-13 | 5.1e-13 | pass |
| `open_slow` | 1.7e-13 | 2.8e-13 | 5.1e-13 | pass |
| `kc2` | 1.7e-13 | 1.4e-13 | 4.0e-13 | pass |
| `single_kc6.5` | 1.7e-13 | 1.4e-13 | 4.0e-13 | pass |
| `kc6_T7` | 1.0e-12 | 7.5e-13 | 1.1e-12 | pass |
| `settings` | 2.3e-13 | 2.6e-13 | 7.4e-13 | pass |

### (b) Independent noise: pass (12 s)

| JAX on the GPU | Equivalent | Inconclusive | Fail | Interval that came closest to its margin | Verdict |
| --- | --- | --- | --- | --- | --- |
| float64 | 24 of 24 | 0 | 0 | `single_kc6.5/halfpp_stn`, 50% of its margin | **pass** |
| float32 | 24 of 24 | 0 | 0 | `single_kc6.5/halfpp_gpe`, 62% of its margin | **pass** |

This table holds differences between our two versions only. How our NumPy version compares with the paper is a
separate question, and this page doesn't answer it.

### (c) Speed

Simulated lane-seconds per wall-second, higher is faster:

| Lanes | NumPy | JAX CPU f64 | JAX GPU f64 | JAX GPU f64, mixed | JAX GPU f32, mixed |
| --- | --- | --- | --- | --- | --- |
| 1 | 9.3 | 150 | 14 | 7 | 13 |
| 16 | 110 | 230 | 430 | 470 | 250 |
| 256 | 700 | 300 | 3,300 | 2,700 | 4,200 |
| 4096 | 740 | 520 | 14,000 | 3,600 | 9,000 |
| 65536 | - | - | 3,600 | 2,800 | 8,700 |

One timed run per cell, on a machine that was also building other things, so read these as rough: some
neighbouring cells differ by more than their settings explain. Compiling isn't included; it adds
seconds to the first call of each shape.

What it shows: on the GPU, JAX beats NumPy clearly from 256 lanes up. On the CPU it doesn't: NumPy is faster from
256 lanes, so JAX there is worth it only for small batches or for lanes with their own settings. Going
from 4096 to 65536 lanes brings no more throughput.

## Not covered

- float32 with the same noise beyond a short CPU test, and batches of mixed settings in (b).
- Settings outside the conditions above, beyond the short tests. One that changes the dynamics a lot
  should get a short check against NumPy first.
- Any GPU but the RTX 3070.

## Run it again

```bash
uv run --group gpu python -m plants.parkinsons.detorakis2015.parity.check same-noise
uv run --group gpu python -m plants.parkinsons.detorakis2015.parity.check stats
uv run --group gpu python -m plants.parkinsons.detorakis2015.parity.check speed
```
