# JAX backend parity: `jaxrate.py` against the NumPy reference

**In progress. A difference here may well be ours, not the paper's.**

`build(backend="jax")` runs the same delayed STN-GPe rate model as the NumPy reference (`model.py`):
the same equations, parameters, RK4 step, delay handling and initial history, written in JAX so that many
seeds and settings run at once on a CPU or a consumer GPU. The NumPy version is unchanged, stays the
default, and is what the JAX one is judged against. This is a check of one of our implementations
against another, our GPU version against our own CPU code. It says nothing about how well either matches the paper.

**Status (dec 25 2026): the pre-registered parity checks pass**, in float64 and float32 (§ Results). NumPy stays
the default and the reference.

## Pre-registration (dec 24 2026, before any parity run)

Script: `parity/check.py`. Question: does the JAX backend give the reference's results, lane by lane
when both get the same noise, and in distribution when they don't?

Conditions, all 5 s at dt = 0.1 ms from a zero history, cortical input 27 until 500 ms, striatal input
60/139.4, and one N(0, 1) sample per step added to each input (as Scenario 3 of Join et al. 2025 does):

| Condition | Cortical input after 500 ms | Striatal sign | Also |
| --- | --- | --- | --- |
| `p27` | 27 | -1 | |
| `p42` | 42 | -1 | |
| `p80_tone` | 80 | -1 | 50 Hz striatal tone, amplitude 2 |
| `p80_tone_fb` | 80 | -1 | the tone, and `u1 = -0.1 x1` |
| `p80_tone_plus` | 80 | +1 (the default) | the tone |

The feedback law is a toy of ours that exercises the closed-loop hook. It isn't Join et al.'s
controller. Both striatal signs are options of the plant ([README.md](README.md)). We compare the two versions
under each, and that says nothing about which one to use.

### (a) Same noise, lane by lane

JAX float64 with `rng="numpy"`, on the CPU and on the GPU, against the reference on the same seeds (5500
to 5507) in all five conditions, every step of 5 s. A sixth case, `settings`, gives each of 32 lanes its
own parameters in one batch: seven parameters scaled by independent factors in 1 +- 0.35 and four delays
of 1 to 10 ms (generator seed 5600), both delay readings and both histories, `p80_tone` inputs.

- **Metric:** the largest |difference| in x1 or x2 (spk/s) over all steps and lanes of a case.
- **Floor:** the same measure between the reference and itself with every new state moved one ulp up
  or down at random. (The Kumaravelu parity bounds sat below the reference's own round-off, so this one is
  measured in the same run.)
- **Pass:** in every case, on both devices, metric <= max(1e-6 spk/s, 10 x that case's floor). One run.

### (b) Independent noise, statistics over seeds

JAX with `rng="jax"` (its own noise, drawn on the device) against the reference with NumPy noise, 64 lanes
per side and condition, seeds 5000 to 5063. The two generators share no numbers, so the sides are
independent samples even where the seed integers match. Analysed: [1, 5) s, sampled every 1 ms.

- **Metrics per lane:** mean and standard deviation of x1 and of x2; the 13-30 Hz rms of x1; with the
  tone, x1's 50 Hz amplitude; in `p42`, x1's peak frequency within 13-30 Hz.

- **Test:** Delta = mean(JAX) - mean(NumPy) over lanes, with a Welch 90 % interval (two one-sided tests at
  alpha = 0.05). The margin is a share of the reference mean with an absolute floor:
  means 2 % (at least 0.2 spk/s); standard deviations, 13-30 Hz rms and 50 Hz amplitude 5 % (at least
  0.2 spk/s); peak frequency 0.5 Hz.
  We chose the margins before running anything, as differences too small to matter to a controller
  comparison; they don't come from the paper.
- **Per metric:** equivalent when the whole interval lies inside +-margin; inconclusive when it
  crosses the margin but holds 0; fail when it crosses the margin and excludes 0, or any value isn't
  finite.
- **Verdict:** pass when every metric is equivalent; fail when any metric fails; otherwise
  inconclusive.
- **Stop rule:** one run. Only if it is inconclusive, one extension with 192 lanes per side on seeds 5200 to 5391, judged on its own lanes
  alone by the same rules. Whatever that says is final: no further seeds, no changed margins.
- **Two judgments:** float64 on the GPU decides whether the backend is trusted. float32 on the GPU is
  judged by the same rules and reported separately; a pass makes it eligible for screens and sweeps if
  the maintainers say so, and float64 stays the default either way.

### (c) Speed

Reported, no pass criterion. 1 s of simulated time without noise, at 1, 16, 256 and 4096 lanes for NumPy and for JAX float64 on the
CPU; also at 65536 on the GPU, in float64 with one setting, float64 mixed and float32 mixed. Each case runs twice and the second run is timed, results back on the host
included. "Mixed" gives every lane its own settings (the 32 of (a), repeated), which is what sweeps
do and costs more than one shared setting. The figure is simulated lane-seconds per wall-second.

## What has been checked (wiring, not parity)

`test_jax.py`, float64 on the CPU, skipped without jax:

- one step from a random history, state and input in six different settings: within 1e-11 spk/s;
- 200 ms with those settings in one batch, a tone, a step in the input, noise and a stimulation
  waveform: within 1e-8 spk/s at every step;
- 100 ms with the feedback hook, split over two `run()` calls: within 1e-8 spk/s;
- a lane runs the same alone or in a batch, for any chunk length and recording interval;
- the noise each input really got, read back from the states with a different spread per input: the
  reference's numbers with NumPy noise; with device noise, the right spread on each input, and draws
  independent of each other, between lanes and in time (added dec 25, after the runs below);
- float32 with the reference's noise, 500 ms: within 2e-3 spk/s at every step (added dec 25, likewise).

`parity/test_check.py` (slow) runs every part of `parity/check.py` in its `--smoke` mode, three lanes on
used-up seeds. It shows that the script runs. Its verdicts mean nothing and aren't reported.

## Results

Run dec 25 2026, once each, from a clean tree, JAX 0.12.1, RTX 3070, 4 CPU threads. The code came to this repository
after the runs, so its history here doesn't show the rules being committed first. Since the runs, the NumPy
reference, the backend and `parity/check.py` have changed only in comments and docstrings.

**What changed after the pre-registration.** The code changed once after these runs were pre-registered, before
any of them:

- **Device seeds:** the device noise keys of all seeds are made in one call instead of one
  by one. A test checks that the keys are the same.
- **What the speed run times:** the plant is no longer reset between the warm-up call and the timed one, so
  setting up the noise isn't timed. The timed call carries on from where the first one ended.

The conditions, seeds, metrics, margins and stop rule didn't change, then or later.

**Verdict: (a) passes; (b) passes in float64, and in float32 too. No extension was needed.** So the
float64 backend is trusted to stand in for the reference within the conditions checked. One of the 29 metrics,
`p42`'s peak frequency, is weak evidence (see (b)). float32 is eligible for screens and
sweeps, which is the maintainers' call. This compares our two implementations with each other, not
with the paper.

### (a) Same noise: pass (992 s)

Largest difference from the reference, spk/s. The bound was 1e-6 in every case.

| Case | CPU | GPU | One-ulp floor | |
| --- | --- | --- | --- | --- |
| `p27` | 4.3e-14 | 4.3e-14 | 5.7e-13 | pass |
| `p42` | 9.9e-14 | 9.9e-14 | 9.5e-13 | pass |
| `p80_tone` | 7.1e-11 | 2.1e-10 | 2.8e-10 | pass |
| `p80_tone_fb` | 2.1e-11 | 2.0e-11 | 1.1e-11 | pass |
| `p80_tone_plus` | 2.8e-12 | 2.9e-12 | 1.7e-12 | pass |
| `settings` | 7.0e-11 | 5.9e-11 | 8.5e-11 | pass |

### (b) Independent noise: pass (93 s)

| JAX on the GPU | Equivalent | Inconclusive | Fail | Interval that came closest to its margin | Verdict |
| --- | --- | --- | --- | --- | --- |
| float64 | 29 of 29 | 0 | 0 | `p42/peak_hz_x1`, 86% of its margin | **pass** |
| float32 | 29 of 29 | 0 | 0 | `p42/peak_hz_x1`, 99% of its margin | **pass** |

**`p42`'s peak frequency is weak evidence.** 64 lanes are too few to judge it: single-lane peaks scatter so much
that a backend identical to the reference would pass this metric only about 53 % of the time (resampling the
reference's own lanes against each other). So its pass says little, for float32 above all, which reached 99 %
of the margin. Nothing suggests a fault: with the same noise, (a), float64 agrees in this condition to
1e-13 spk/s. The stop rule allows no more seeds, so we ran none; a future check should start with 192 lanes, where
an identical backend would pass about 99 % of the time.

This table holds differences between our two versions only. How our NumPy version compares with the paper is a
separate question, and this page doesn't answer it.

### (c) Speed

Simulated lane-seconds per wall-second, higher is faster:

| Lanes | NumPy | JAX CPU f64 | JAX GPU f64 | JAX GPU f64, mixed | JAX GPU f32, mixed |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.43 | 180 | 4.6 | 4.7 | 7.7 |
| 16 | 6.3 | 820 | 75 | 77 | 110 |
| 256 | 97 | 960 | 840 | 840 | 1,600 |
| 4096 | 520 | 860 | 5,100 | 9,700 | 15,000 |
| 65536 | - | - | 5,000 | 4,900 | 12,000 |

One timed run per cell, on a machine that was also building other things, so read these as rough: some
neighbouring cells differ by more than their settings explain. Compiling isn't included; it adds
seconds to the first call of each shape.

What it shows: JAX beats NumPy at every batch size measured, and on the CPU too, where a small batch gains
most. The GPU overtakes JAX on the CPU somewhere between 256 and 4096 lanes. Going from 4096 to 65536 lanes
brings no more throughput.

## Not covered

- float32 with the same noise beyond a short CPU test, and batches of mixed settings in (b).
- Settings outside the conditions above, beyond the short tests. One that changes the dynamics a lot
  should get a short check against NumPy first.
- Any GPU but the RTX 3070.

## Run it again

```bash
uv run --group gpu python -m plants.parkinsons.holgado2010.parity.check same-noise
uv run --group gpu python -m plants.parkinsons.holgado2010.parity.check stats
uv run --group gpu python -m plants.parkinsons.holgado2010.parity.check speed
```
