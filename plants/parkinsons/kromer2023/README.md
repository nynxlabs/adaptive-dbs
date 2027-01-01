# Kromer, Bokil & Tass 2023: cortical pulses and the wiring of the STN and GPe

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** Three of our six sets of runs are done, and 15 of their 27 checks pass
([scores](#where-it-stands)). The other three haven't been run.

A network of 100 STN and 300 GPe cells on a line, each connected to its neighbors, driven by 1000 cortical and 1000 striatal
Poisson generators. The paper sends pulses to the cortex and asks what the responses of STN and GPe cells say about the wiring.

Our implementation, written from the paper only: Kromer, Bokil & Tass (2023), *Front Neuroinform* 17:1217786
([doi:10.3389/fninf.2023.1217786](https://doi.org/10.3389/fninf.2023.1217786), CC BY 4.0). We haven't opened its authors' code.

- `params.py`: constants with their sources
- `wiring.py`: the paper's three networks (N, D and S), and cutting an input
- `model.py`: the equations, the generators and the integrator (`Network`, 0.05 ms steps, numba)
- `controlled.py`: `KromerPlant`, the shared `Plant` interface, and the pulse train
- [`adapters/kromer2023_panels.py`](../../../adapters/kromer2023_panels.py): the paper's experiments

One simulated second takes about a third of a second on one CPU thread.

```python
from adapters.interface import StimCommand
from plants.parkinsons.kromer2023 import KromerPlant

plant = KromerPlant({"network": "N", "n_stn_gpe": 3, "lead_in_ms": 1000}, seed=0)
plant.reset()
r = plant.step(0.4, StimCommand(on=True, frequency_hz=1 / 1.7))
print(r.observation.values["stn_rate"][:60])      # 1 ms bins after the first pulse
```

Tests: `uv run pytest -q plants/parkinsons/kromer2023 tests/test_kromer2023_panels.py`.

## What it can stand in for

It suits questions about cortical stimulation and evoked responses. It isn't a stand-in for STN DBS as it is:

- **The pulses go to the cortex.** There's no current into the STN, electrode or pulse shape, so the plant doesn't offer one. Adding it
  would be our extension.
- **It has no parkinsonian state.** Its rates are fitted to anesthetized rats with dopamine intact. The D- and S-networks only change the
  wiring.
- **It has no field potential.** It gives two signals at 1 kHz, `stn_rate` and `gpe_rate`, each the mean over the center third of the cells.

A controller sets the pulse rate and on/off. The rate limits (0.1 to 200 Hz) are ours: the paper uses one pulse or pair every 1.7 s.

| Config | Default | Meaning |
| --- | --- | --- |
| `network` | `"N"` | `"N"` nearest cells, `"D"` a tenth of connections moved by 0.15, `"S"` every second cell skipped |
| `n_stn_gpe` | 3 | STN to GPe connections per cell: 3 or 30, each with its own conductances |
| `sites` | `((0.0, 0.0),)` | where each pulse goes: (coordinate, lag in ms). |
| `network_seed` | none | fixes the network, so that `seed` only changes the trial |
| `lead_in_ms` | 0 | time simulated before time 0. The paper drops 30 to 40 s |
| `mu_scale`, `conductances`, `sigma_s` | the paper's | Table 3's factor, its conductances, the width of the pulse's profile |
| `msn_ramp`, `u2_off`, `autapses` | [our choices](#what-we-chose) | the other options |

## Where it stands

Before running anything, we wrote down what counts as a match, from numbers and statements in the paper's text and tables. None comes
from reading a plot. How close is close enough was our choice. The runs are from dec 25 and 26 2026, on seed 0 only, in double
precision, with the paper's own number of trials in each run.

| Runs | From | Checks passed |
| --- | --- | --- |
| mean firing rates | §2.1.3 | 0 of 8 |
| responses to a cortical pulse | Fig. 3 | 4 of 8 |
| the same with one input cut | Fig. 4 | 11 of 11 |
| spread of single-cell rates in the three networks | Fig. 6 | not run, 15 checks |
| responses along the line in the three networks | Figs. 5, 7 | not run, 8 checks |
| a priming pulse before the test pulse | Fig. 9 | not run, 13 checks, and its code isn't here |

### Mean firing rates: 0 of 8

The mean of 12 networks, 10 s each after 30 s. A check passes within 5%. Our standard errors are 0.03 to 0.15 Hz.

| Rate, Hz | Paper | Ours |
| --- | --- | --- |
| STN with cortical input alone | 20.7 (target) | 15.2 |
| STN with cortical input and Poisson GPe spikes | 11.8 (target) | 8.6 |
| GPe with Poisson STN spikes and no inhibition, 3 connections | 47.1 | 50.3 |
| the same, 30 connections | 47.0 | 50.5 |
| whole network, 3 connections: STN | 13.6 | 10.8 |
| whole network, 3 connections: GPe | 30.5 | 27.8 |
| whole network, 30 connections: STN | 11.8 | 9.3 |
| whole network, 30 connections: GPe | 30.4 | 28.3 |

**We're still looking for why.** We wrote the cells a second time from the paper's text, separately from this code, and got the same rates
for the first four rows to within 0.3 Hz. So a slip in our code is less likely, but both could share a wrong reading. We also ran three of our other choices
([below](#what-we-chose)): `u2_off`, `autapses`, and 5.81 nS from striatum to GPe. None moves a rate by more than 0.3 Hz. In short runs
we also tried about 20 changes to the cells, the noise and the inputs. None brings all eight within 5%. The closest brings four within 5%, with the
largest miss at 11% instead of 27%. We found it after seeing the misses, so it isn't in the score, and we're still checking it.

### Responses to a cortical pulse: 4 of 8

The center STN and GPe cell of one network, over five trials of 500 pulses.

| Check | Ours | |
| --- | --- | --- |
| STN, 3 connections: early excitation, late excitation, late inhibition, in order | peaks at 7 and 51 ms, then below baseline from 64 to 83 ms | holds |
| STN, 30 connections: the same | peaks at 7 and 47 ms, then below baseline for 39 ms | holds |
| GPe, 3 connections: early excitation, inhibition, late excitation, in order | peak at 15 ms, lowest at 28 ms, peak at 51 ms | holds |
| GPe, 30 connections: the same | our rule finds no early excitation | misses |
| GPe response starts at about 7 to 10 ms (6 to 11 passes) | 10 ms | holds |
| STN response starts at about 5 to 6 ms (4 to 7 passes) | 2 ms | misses |
| STN late inhibition is long (ours: at least 1.5 times the late excitation) | 19 ms against 18 ms, 1.06 times | misses |
| GPe early excitation is larger with 3 connections than with 30 | 0.3 spikes/s larger, we asked for 1 | misses |

Two of the misses come from our own rule. With 30 connections the GPe has a small early rise, to about 33 spikes/s from a baseline of 26, too small
for the rule. So the rule took the late peak for the early one. The early peaks themselves are about 60 (3 connections) and 33 (30 connections)
spikes/s. We wrote the rule before the run, so the checks stay missed. We also found later that the limit in the last check is within the
noise. And we found no rule in the paper for when a response starts: ours is the first 3 ms above 4 standard errors, which may be earlier
than what the paper means.

### One input cut: 11 of 11

The same cells, with one input cut to the center three cells of a population. Each number is the cut response over the uncut one, at the
times of the uncut one's peaks. Below 0 means the change has the other sign.

| Input cut | The paper says | Ours | We asked for |
| --- | --- | --- | --- |
| cortex to STN | STN early excitation smaller | 0.00 | at most 0.9 |
| | STN rate lower | 0.77 | at most 0.95 |
| | GPe early excitation much smaller | -0.01 | at most 0.5 |
| GPe to STN | STN late excitation much smaller | -0.16 | at most 0.5 |
| | STN late inhibition much smaller | -1.04 | at most 0.5 |
| | STN rate higher | 1.42 | at least 1.05 |
| | GPe rate higher | 1.21 | at least 1.05 |
| | GPe early excitation larger | 1.82 | at least 1.05 |
| striatum to GPe | STN late excitation smaller | -0.18 | at most 0.9 |
| | STN late inhibition shorter | 0 (none found) | at most 0.9 |
| | GPe inhibition much smaller | 0.20 | at most 0.5 |

These checks are about directions and rough sizes, so they don't show that the sizes match. They look at fixed times: a peak that moves isn't scored.
Without the striatum, our STN still rises to about 18 spikes/s at 80 to 90 ms. The uncut responses are the same trials as in the section above.

We changed three of our scoring rules on dec 25 2026, because they counted noise as signal. By then we had seen the first two sets of scores, and the
changed rules aren't used in either. One of them is used here, for the STN late inhibition when the GPe is cut. With the old rule that check passes too, at 0.37.
We also kept seed 0, as planned, instead of a fresh one, so these 11 aren't an independent confirmation.

To repeat the cut inputs (about 1.7 CPU-hours; `workers` sets the threads):

```bash
uv run python -c "
from adapters import kromer2023_panels as k
config = dict(n_trials=5, n_pulses=500, period_ms=1700, lead_ms=40000, workers=8)
t = k.blocks(config, seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

`evoked` takes the same settings (about 1 CPU-hour). For the firing rates, `tuning` takes `n_sims=12, lead_ms=30000, count_ms=10000` (about 20 CPU-minutes).

## What we chose

Where we didn't find a detail, or read a passage one way, this is what we do. Names in `code` are options.

| Detail | What we do |
| --- | --- |
| weight of u2 in the STN cell | 0.1 (`u2_off`: 0) |
| striatum to GPe, 3 connections | 5.81 nS from Table 3; in the tuning runs 5.54 nS from §2.1.3 |
| Table 3's factor of 0.85 | everywhere except in the tuning runs |
| last ramp of the striatal response (Eq. 12) | a share of the baseline rate, so that it climbs back to baseline (`msn_ramp="literal"`: a rate per ms) |
| unit of the noise strength theta | mV²/ms |
| a GPe cell inhibiting itself | no (`autapses`: yes) |
| which connections move in the D-network | a tenth of each of the five pathways. One takes the nearest cell its sender doesn't already reach; past the end of the line, one of the last cells |
| cortical spikes a pulse evokes | all in one time step, on top of the background |
| a second signal during a striatal cell's response | starts the response over |
| first and last cell | on the two ends of the line |
| starting state | voltages uniform between rest and threshold, everything else 0 |
| what counts as an early or late excitation or inhibition | `stn_features` and `gpe_features` in `adapters/kromer2023_panels.py` |

## You could help by

- telling us where one of the details above is given, if we missed it
- running the cells in your own code and comparing your firing rates with ours

## Patents

The paper says its authors have filed a patent application on its two-site stimulation method. We didn't find the application itself. We
left the code for that experiment (Fig. 9) out, and the rest doesn't use it. We're not lawyers. If you want to use two-site stimulation in
a device or on people, check first.
