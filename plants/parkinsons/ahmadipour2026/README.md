# Ahmadipour et al. 2026: how much of the STN to stimulate

**in progress. a difference here may well be ours, not the paper's.**

A spiking network of 13,872 cells and about 8.8 million synapses: two kinds of striatal output cell (D1 and D2), fast-spiking cells
(FSN), two kinds of GPe cell (GPe-TI and GPe-TA) and the STN. The synapses from the STN to the GPe have short-term plasticity: they get
stronger or weaker as they're used. Stimulation takes over a share of the STN's axons, and the paper asks how large that share has to be to
bring beta down.

Our implementation, written from Ahmadipour, Fattorini, Meneghetti & Mazzoni (2026), "In silico model of basal ganglia deep brain stimulation
in Parkinson's disease captures range of effective parameters for pathological beta power suppression", *PLOS Comput Biol* 22:e1013280
([doi](https://doi.org/10.1371/journal.pcbi.1013280), CC BY 4.0). We haven't opened its authors' code.

**Status: being checked.** Going off the paper, 40 of our 45 checks pass so far ([scores](#how-far-we-got)).

## What's here

| File | Holds |
| --- | --- |
| `params.py` | Tables 1-5, the condition (`NetworkParams`) and our numerics |
| `model.py` | `Network`: Eq. 1-7 compiled with numba, a plain NumPy right-hand side the tests compare it with, and `synapse_response` for one plastic synapse |
| `controlled.py` | `Ahmadipour2026Plant`, the shared `Plant` interface |
| `analysis.py` | the paper's measures: band power (Eq. 9-11), mean beta frequency (Eq. 12), phase locking (Eq. 13-14), the share of axons needed; needs scipy |

[`adapters/ahmadipour2026_panels.py`](../../../adapters/ahmadipour2026_panels.py) runs the paper's conditions. One simulated second takes
about 5 s on one CPU thread.

## As a plant

- `amplitude` is the paper's intensity: the fraction of STN axons (0 to 1) that carry the stimulator's pulses instead of their own cell's
  spikes. The same axons stay recruited as it grows. `frequency_hz` and `on` can be set too. There's no pulse width: a pulse is one event.
- Steps are whole milliseconds. Signals, at 1 kHz: the mean firing rate of each population (`stn_rate`, `gpe_ti_rate`, `gpe_ta_rate`,
  `d1_rate`, `d2_rate`, `fsn_rate`). `plant.counts()` gives the paper's activity, spikes per ms. The model has no LFP.
- `PlantConfig(pattern="poisson")` draws random pulse times, one train for every stimulated axon; `"poisson-independent"` gives each axon
  its own.
- `NetworkParams(dd=0.166)` is the healthy network, the default 0.5 the parkinsonian one: it changes how hard the D2 cells are driven.
  `phi` adds the synaptic alterations of Table 5; `stp_onto=()` switches plasticity off.

```python
from adapters.interface import StimCommand
from plants.parkinsons.ahmadipour2026 import Ahmadipour2026Plant

plant = Ahmadipour2026Plant(seed=0)
plant.step(2.0, StimCommand())
r = plant.step(1.0, StimCommand(on=True, amplitude=0.4, frequency_hz=130.0))
r.observation.values["stn_rate"]        # 1000 samples, Hz
```

`NetworkParams(scale=0.1)` makes a tenth of the network, with weights scaled up to match, for checking code. It isn't the paper's model.

## How far we got

Every number we check against is printed in the paper's text; none is read off a plot. We wrote down the checks, their margins (ours) and
the seed before the first scored run, and ran each group once. Like the paper, we average four networks (seeds 401 to 404), each simulated for
6 s with the first 2 s dropped. Pulses are 7 ms apart.

| What | Checks passed |
| --- | --- |
| One plastic synapse of each type (Fig. 5) | 9 of 9 |
| Healthy and parkinsonian networks, no stimulation | 13 of 14 |
| 40% of axons stimulated | 11 of 13 |
| How many axons it takes | 4 of 6 |
| Pulses at random times (Fig. 4A) | 3 of 3 |

**Our margins.** Firing rates: within 15% for a change, inside the paper's range for a level. Beta: within 0.1 in the ratio. Gamma:
within a factor of 1.5, wider because it starts from a small number. Phase locking: within 0.1. The D2/D1 ratio: within 20%. Share of axons: within 10
points, or 4 points where the paper gives 8%. A rise or fall without a size only has to go the right way, and a trend over the share of axons needs
a rank correlation of at least 0.8. Single synapses: they settle within 100 ms of the paper's 300 ms and 50 ms of its 100 ms, overshoot by at least
5% where the paper says they rise first, and rank in the same order.

**No stimulation.** All six healthy firing rates are in the ranges the paper gives. In our parkinsonian network STN beta is 6 times the healthy
level; the paper's text gives the direction, not a size.

| | Paper | Ours | |
| --- | --- | --- | --- |
| phase locking of STN and D2, healthy | about 0.3 | 0.31 | passes |
| the same, parkinsonian | about 0.7 | 0.78 | passes |
| D2 rate over D1 rate, healthy | 0.37 | 0.28 | misses |
| the same, parkinsonian | 1.36 | 1.21 | passes |

**40% of axons stimulated.** Each number is the value with stimulation over the value without it. The paper's are its printed percentages,
turned into ratios.

| | Paper | Ours | |
| --- | --- | --- | --- |
| beta: GPe-TI | 0.27 | 0.24 | passes |
| beta: GPe-TA | 0.29 | 0.24 | passes |
| beta: D1 | 0.41 | 0.34 | passes |
| beta: D2 | 0.21 | 0.16 | passes |
| gamma: D1 | 6.55 | 5.39 | passes |
| gamma: D2 | 2.34 | 2.21 | passes |
| rate: GPe-TI | 1.18 | 1.13 | passes |
| rate: GPe-TA | 1.43 | 1.31 | passes |
| rate: D1 | 2.83 | 2.34 | misses |
| rate: D2 | 1.59 | 1.47 | passes |
| rate: FSN | 0.58 | 0.64 | passes |
| rate: STN | falls | 0.89 | passes |
| phase locking of STN and D2 (the value itself) | about 0.3 | 0.44 | misses |

**How many axons it takes** to bring a measure to the healthy level and keep it there, in steps of 2% up to 60%:

| | Paper | Ours | |
| --- | --- | --- | --- |
| STN beta, with plasticity | about 40% | 42% | passes |
| STN beta, without plasticity | 8% | 14% | misses |
| D2 beta, with plasticity | about 40% | not by 60% | misses |
| phase locking, with plasticity | about 40% | 48% | passes |

The other two checks, that STN beta and the STN's rate fall as the share grows, both pass.

- **The 14% is a shaky number.** "Healthy" here means at or below the mean plus one standard error of our four healthy networks. That level is
  our reading, and with four networks it moves: in the second run below it went up, and the same network without plasticity then needed 10%.
- **Still looking for why** D1 speeds up less, and why D2 beta stays above the healthy level.

**Pulses at random times.** The paper reports that they don't bring STN beta down, and that it rises with the share of axons. We didn't find
whether all stimulated axons get the same random pulses, and chose that they do before any run. That way, STN beta at 60% of axons is 3.3
times its level without stimulation, and all three checks pass. We also ran it with separate random pulses for each axon, without a check:
there beta falls, to 0.14 times at 60%.

**One choice, the other way.** We didn't find whether a spike's effect uses the synapse's state from before or after that spike changes it, and
we use before. Our rule was to run the other one once if the main checks didn't all pass, and to show it beside the score, never instead of it:

| With `Numerics(stp_order="after")` | Before (our choice) | After |
| --- | --- | --- |
| 40% of axons stimulated | 11 of 13 | 9 of 13 |
| How many axons it takes | 4 of 6 | 4 of 6 |
| STN beta, with plasticity | 42% | 38% |
| STN beta, without plasticity | 14% | 10% |
| phase locking, with plasticity | 48% | not by 60% |

**Settings.** `adapters/ahmadipour2026_panels.py`, double precision, runs from december 25 and 26, 2026. All with `networks` 4, `t_onset_s` 0,
`t_from_s` 2, `t_end_s` 6 and seed 401. The healthy network is `dd` 0.166 and the parkinsonian one 0.5; stimulation is `interval_ms` 7.
`fractions` go from 0.02 to 0.6 in steps of 0.02, and for the random pulses from 0.04 to 0.6 in steps of 0.04. The synapses get a 500 ms train,
with `settle_within` 0.05. Since those runs only comments in this code have changed.

## What we couldn't find in the paper, and what we chose

| Not found | Ours |
| --- | --- |
| starting state | V uniform in [-70, -60] mV, everything else at rest |
| whether a spike's conductance uses F and D from before or after its own jump | before (`Numerics(stp_order="after")` for the other) |
| what happens when the exponential overflows on a spike's upstroke | V counts as at most V_peak inside the Runge-Kutta stages |
| how a delay that falls between two steps is rounded | to the nearest step, so 1.7 ms runs as 1.72 ms |
| when stimulation starts | at the start of the run, so 2 s before we measure |
| self-connections | none; every other pair is linked by its own coin flip |
| whether stimulated axons share one random pulse train | yes (`pattern="poisson-independent"` for the other) |
| what counts as STN activity under stimulation | the spikes of all STN cell bodies, not the pulses |
| which beta and gamma power the printed changes use | the corrected power of Eq. 10 |
| how the healthy range is set | up to the mean plus one standard error of the healthy networks |
| which connections Table 5's group names cover | every one among the populations named; not used in the scores |
| window of the spectrum, filter before the phase | Hann; second-order Butterworth, both ways |

In the GPe and STN cells (Eq. 1) the exponential term is `exp((V - V_th) / delta_T)`. For Eq. 10 we subtract the expected spectrum of the binomial
counts, where the paper draws them at random.

## Not run yet

- the map over frequency and share of axons (Fig. 4B)
- the supplement's variants: other time constants, one synapse type at a time, plasticity at one target only, and altered synapses (S2, S3, S5
  and S6 Figs.)

Both are in the code.

## Tests

```bash
uv run pytest -q plants/parkinsons/ahmadipour2026 tests/test_ahmadipour2026_panels.py
```

They check the code against the equations and the printed tables, not against the paper's results.

## You could help by

- telling us where one of the settings above is given, if we missed it
- running it and comparing your numbers with ours
