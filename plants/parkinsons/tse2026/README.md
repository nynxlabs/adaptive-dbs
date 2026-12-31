# plants/parkinsons/tse2026

**in progress. a difference here may well be ours, not the paper's.**

Two of the three models in Tse, Ermentrout & Rubin (2026), "Reconciling contradictory models of
subthalamic nucleus contributions to basal ganglia beta oscillations", *PLoS Comput Biol*
22(8):e1013942 (CC BY 4.0): the firing-rate model and the single cells under periodic inhibition. Our
implementation, written from the paper and its supplement alone.

**Status: being checked.** Both models run, and we've scored them once, going off the paper alone: 48 of 52
checks pass ([scores](#how-far-we-got)).

**Not included: the paper's third model, the large spiking network** (7,608 cells, Fig. 10 to 13). We haven't
found every setting it needs, such as the input to its striatal cells and its synaptic weights, so we haven't
built it. The scores here say nothing about it.

The paper asks why some models need the STN for beta and others find the STN dampens it. Its answer: a
leaky STN cell fires out of phase with the pallidum and weakens beta, a quadratic or exponential one
fires in phase and strengthens it.

| File | Holds |
| --- | --- |
| `params.py` | Tables 1 to 3 and the example cells |
| `rate.py` | the rate model of STN, GPe (Proto), FSI and D2 cells (Eq. 1) |
| `cells.py` | single leaky, quadratic and exponential cells under periodic inhibition, and the time-to-spike map (Eq. 2-6) |
| `controlled.py` | `Tse2026RatePlant`, the rate model behind the shared `Plant` interface |
| `test_tse2026.py` | checks of the code against closed forms, integrals and scipy, on made-up values |

## Run it

```python
from adapters.interface import StimCommand
from plants.parkinsons.tse2026 import (
    EXAMPLES, AddedInput, RateModel, RateParams, Tse2026RatePlant, fixed_points, oscillation,
)

rates = RateModel(RateParams(delay_ms=16.0), start=(15, 50, 15, 1)).run(8000.0)   # ms; (steps, 4) in Hz
oscillation(rates[-20000:], dt_ms=0.1)          # Proto's amplitude and frequency, the STN's phase

fixed_points(EXAMPLES["QIF"])                   # [(phase in degrees, stable), ...]

plant = Tse2026RatePlant(AddedInput("STN", max_amplitude=50.0), RateParams(delay_ms=16.0), seed=0)
plant.step(0.5, StimCommand(amplitude=-20.0, on=True)).observation.values["proto_rate"]
```

`adapters/tse2026_panels.py` runs the conditions of Fig. 3, 4, 6 to 9, S4 and S5. Each entry takes its grids, run
length and thresholds as a `config`; `tests/test_tse2026_panels.py` shows the keys. Tests:
`uv run pytest -q plants/parkinsons/tse2026 tests/test_tse2026_panels.py`.

## As a plant

- **The stimulation is our addition; the paper has none.** `amplitude` is a constant input added to one
  population's `I_p`, in Eq. 1's units, with `on`. No pulses, frequency or pulse width. The target and
  the range are required arguments. The input starts off, so a controller has
  to send `on=True` as well as an amplitude, or nothing is added.
- **The shared stimulation metrics don't fit this input.** They count pulses and there are none, so energy and time on
  read 0 and the mean amplitude is undefined, however strong the input is. Don't compare controllers' cost here with them.
- Steps are whole milliseconds. Signals, at 1 kHz: `stn_rate`, `proto_rate`, `fsi_rate`, `d2_rate` (Hz).
- `RateParams(delay_ms=...)` is the Proto to STN delay the paper uses to shift the phase; the paper says
  it doesn't stand for a physiological mechanism. 0 is its damping case and 16 its amplifying case.
- **For a lasting rhythm, set `delay_ms=16`.** With the defaults (no delay, Table 2's strengths) the rhythm
  dies out and the rates settle, so a controller has no beta to suppress.
  At 16 ms the mean rates are about 13.1 (STN), 54 (Proto), 9.9 (FSI) and 2.8 Hz (D2). The last two sit just
  outside Table 1's target ranges; this isn't one of the scored checks.
- No noise, no healthy setting and no LFP.

## How far we got

The checks come from the paper's text, tables and captions, none from a value read off a plot. We wrote them,
their margins and the seeds down before the first run. The rate model ran on five seeds (0 to 4), which only draw its
start, and every check gave the same answer on all five. The single cells have nothing random, so they ran once.

| Part of the paper | Checks passed |
| --- | --- |
| Fig. 3: switching on the STN in the rate model | 7 of 9 |
| Fig. 4: drive, connection strength and delay in the rate model | 18 of 18 |
| Fig. 6 to 8 and S4: the example cells | 9 of 11 |
| Fig. 9: single cells over Table 3's ranges | 8 of 8 |
| S5: the same with sinusoidal inhibition | 6 of 6 |
| **All** | **48 of 52** |

The four that don't pass yet:

- **Two firing rates, with the STN connected and no delay.** FSI is 8.2 Hz (target 10 to 20) and D2 is 3.3 Hz
  (target 0.5 to 2.5). STN (15.6) and Proto (46.1) are in range. We didn't find which condition the targets
  describe, so testing them here was our choice. With the STN disconnected all four are in range (15.8, 45.5,
  11.3 and 2.1 Hz), but we saw that afterwards, so it isn't scored.
- **The two example cells under sinusoidal inhibition (S4).** We expected each to lock to its inhibition, and
  neither does. We didn't find that figure's inhibition amplitude stated on its own, so we used the example
  cells' value. The LIF cell resets to 0 here, as the figure's caption says. Still looking for why.

Worth knowing about the ones that pass:

- With no delay and Table 2's strengths, the rhythm doesn't just shrink in our build, it dies out. So Fig. 3's
  phase check there reads a fading signal. Fig. 4's phases, where the rhythm lasts, are better evidence.
- In S5, 21 to 29% of the settings lock, and the LIF cell only locks in the lower half of its amplitude range.

Starting the rate model from 0, halving its time step, finer steps for the cells, or an LIF reset of 0 all give
the same 48. Counting amplitude as half the peak-to-peak range gives 47.

The settings behind the scores, for `adapters/tse2026_panels.py`. The pass limits are kept with our records for
each paper, which aren't public yet.

| Runs | Settings |
| --- | --- |
| rate model | 8 s at 0.1 ms, measured over the last 2 s; a rhythm counts from 1 Hz peak to peak |
| Fig. 4, amplitude and frequency | Proto's drive -60 to -20 by 5, STN to Proto strength 0 to 4 by 0.5 |
| Fig. 4, where the rhythm starts and stops | drive -300 to 300 by 20, strength 1, 2 and 3 |
| Fig. 4, delay | 0, 4, 8, 12 and 16 ms, strength 0.5 to 4 by 0.5 |
| single cells | 121 starting phases, 400 steps per half period |
| Fig. 9 and S5 | 31 x 31 values over Table 3's ranges |

## What we didn't find in the paper, and what we chose

| Not found | Ours |
| --- | --- |
| solver, step and start of the rate model | RK4 at 0.1 ms; the start is explicit, drawn from Table 1's target ranges in the plant |
| which condition Table 1's target rates describe | in the plant they only set where it starts; Fig. 3's checks read them with the STN connected and no delay |
| what "oscillation amplitude" means | Proto's peak-to-peak range |
| sweep limits and grids of Fig. 4 and 9 | the settings above |
| LIF reset in Fig. 7 | -0.2, from Methods; 0, from two supplement captions, is an option (`lif_reset`) |
| inhibition amplitude in S4 Fig. (sinusoidal inhibition) | the example cells' value |

## You could help by

- **Finding something we missed.** The paper is free to read. If it does say one of the things in the table above, tell us the
  section.
- **Checking our constants.** Compare `params.py` with the paper's Tables 1 to 3 and its Methods. It's a list of numbers.
- **Trying a controller on it.** `Tse2026RatePlant` with `delay_ms=16` has a lasting rhythm to work against.

If you write code for the rebuild, please don't open the authors' code first: this version has to come from the paper alone
([why](../../../AGENTS.md#rules-that-protect-the-science), rule 3). Tell us in our
[discussions](https://github.com/nynxlabs/adaptive-dbs/discussions).
