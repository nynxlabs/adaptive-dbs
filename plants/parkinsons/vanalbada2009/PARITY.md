# JAX backend parity: `jaxfield.py` against the NumPy reference

> **in progress. a difference here may well be ours, not the paper's.**

`build(params, n, backend="jax")` runs the same van Albada & Robinson model as the NumPy reference
(`model.py`): the same equations, parameters, delays, 1 ms step, exact filter integration and starting
point, written in JAX so that many settings and noise streams run at once on a CPU or a consumer GPU.
`adapters/grado2018_jax.py` closes the loop with Grado et al.'s phase/power-triggered stimulation, with a
phase, threshold and amplitude per lane. NumPy is unchanged, stays the default, and is what the JAX
version is judged against. This checks one of our implementations against another. It says nothing about how well either
matches the papers; [README.md](README.md#how-far-we-got) has those scores.

**Status (dec 25 2026): the pre-registered parity checks pass**, in float64 and float32 (§ Results).

## Pre-registration (dec 25 2026, before any of these runs)

Script: `adapters/grado2018_parity.py`. Question: does the JAX version give the reference's results, step by
step when both get the same noise, and in distribution when they don't? Settings: the choices of
our Grado 2018 rebuild, going off the paper (full parkinsonian state, filter at 18 Hz, 0.042 mV per mA, noise SD 2 /s).

### (a) Same noise, step by step

JAX in float64 with the reference's generator, on the CPU and the GPU, 20 s of every step:
the healthy and the full parkinsonian state without stimulation (32 lanes each); the closed loop at 32 random
points of the search box; and 16 settings side by side, each with every connection strength, sigma and
the drive scaled by its own factor in 1 +- 0.10.

- **Metric:** the largest |difference| in the GPi potential (mV) over all steps and lanes.
- **Floor:** the same between the reference and itself with its state moved one ulp at random at every step.
- **Pass:** in every case, on both devices, metric <= max(1e-6 mV, 10 x that case's floor), and every lane
  delivers the reference's number of pulses. One run. A case whose floor is above 0.001 mV doesn't pass: a
  nudge that moves a pulse would make the bound meaningless. (Added after a code review, before any run.)

### (b) Independent noise, statistics

JAX with its own noise, on the GPU, against NumPy: eight conditions (off; the suppressing phase 2.06 rad at 1,
2.37 and 5 mA; the opposite phase; two higher thresholds; phase 0), 256 lanes per side and condition, 10 s to
settle and 50 s measured.

- **Per lane:** mean beta power (dB), pulses per second, mean and SD of the GPi potential.
- **Test:** a Welch 90 % interval on mean(JAX) - mean(NumPy). Margins: 0.2 dB; 2 % of the pulse rate (at least
  0.1 /s); 0.05 mV; 2 % of the SD. We chose them as differences too small to matter to a sweep or an optimizer
  comparison; they don't come from the papers.
- **Per metric:** equivalent when the interval lies inside the margin; inconclusive when it crosses the margin
  but holds 0; fail when it crosses the margin without 0, or a value isn't finite. **Verdict:** pass when all are
  equivalent, fail when any fails, otherwise inconclusive.
- **Stop rule:** one run. Only if inconclusive, one extension with 1024 lanes on other seeds, judged alone and final.
- float64 decides whether the backend is trusted; float32 is judged by the same rules and reported separately.

### (c) Speed

Reported, no pass criterion: 5 s of the closed loop at random points, run twice, the second timed, in
simulated lane-seconds per wall-second.

## Results

Run dec 25 2026, once each, from a clean tree, JAX 0.12.1, RTX 3070, 4 CPU threads. The code came to this repository
after the runs, so its history here doesn't show the rules being committed first. Since the runs, the NumPy reference, the
backend and the parity script have changed only in comments, docstrings and import paths. The parts of
`adapters/grado2018.py` and `adapters/grado2018_jax.py` that these runs didn't use are left out here.

**What changed after the pre-registration,** before any of the runs: the limit on the floor in (a), which makes that
check stricter, and the script now prints an overall verdict for (b).

**(a) Same noise: pass.** The largest difference anywhere is 1.4e-13 mV, under the round-off floor in every case.

| Case | Largest difference, CPU / GPU (mV) | Floor (mV) | Pulses |
| --- | --- | --- | --- |
| healthy | 6.2e-15 / 5.3e-15 | 1.2e-14 | none |
| full parkinsonian | 1.2e-14 / 1.2e-14 | 3.9e-14 | none |
| closed loop, 32 random points | 1.2e-14 / 1.6e-14 | 4.3e-14 | 8238, the same number in every lane |
| 16 different settings | 1.4e-13 / 1.3e-13 | 5.3e-13 | none |

**(b) Independent noise: pass in float64 and in float32**, 31 of 31 metrics equivalent in each. The beta power
means differ from NumPy's by at most 0.046 dB (float64) and 0.022 dB (float32); the margin is 0.2 dB. The interval that
came closest to its margin is the pulse rate at the highest threshold, at 50% of it (float64) and 46% (float32). The mean GPi
potential is an easy one: its margin is about nine times the spread between lanes. No extension was needed.

**(c) Speed**, simulated lane-seconds per wall-second. One run on a machine with other jobs, capped at 4 CPU threads, so
the NumPy row is probably low.

| Lanes | NumPy | JAX, CPU, float64 | GPU, float64 | GPU, float32 |
| --- | --- | --- | --- | --- |
| 64 | 386 | | | |
| 1024 | 2185 | 5165 | 21,100 | 50,500 |
| 4096 | 2498 | | | |
| 16,384 | | | 136,000 | 479,000 |
| 65,536 | | | 152,000 | 593,000 |
| 262,144 | | | 154,000 | 544,000 |

## What this doesn't show

- None of the scores on [the circuit's page](README.md) or
  [the controller's page](../../../controllers/parkinsons/grado2018/README.md) come from this backend.
- (a) covers 20 s and (b) 60 s per lane, in the full parkinsonian state (and, without stimulation, the healthy
  one). In (b) every condition is the full parkinsonian state, and no lane has its own circuit settings.
- float32 is checked in the eight conditions of (b) only.
- Forward Euler is only covered by short tests.
- Any GPU but the RTX 3070.

## Run it again

```bash
uv run --group gpu python -m adapters.grado2018_parity same-noise
uv run --group gpu python -m adapters.grado2018_parity stats
uv run --group gpu python -m adapters.grado2018_parity speed
```
