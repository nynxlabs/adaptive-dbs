# plants/parkinsons/mirkhani2025

> **in progress. a difference here may well be ours, not the paper's.**

A population of phase oscillators that stands for beta activity in rats with a model of Parkinson's disease, with pulses timed to its
phase. From Mirkhani, McNamara, Oliviers, Sharott, Duchet & Bogacz, "Response of Neuronal Populations to Phase-Locked Stimulation:
Model-Based Predictions and Validation" (2025, J Neurosci 45:e2269242025, CC BY 4.0,
[doi](https://doi.org/10.1523/JNEUROSCI.2269-24.2025)).

**State: being checked.** Everything here comes from the paper and its Extended Data, and this is how far we got. We haven't opened the
authors' code or the rat recordings.

## What it is

200 noisy oscillators, each pulled toward the others (a Kuramoto model), in steps of 0.5 ms:

    d theta_i/dt = omega_i + (K/N) sum_j sin(theta_j - theta_i) + noise - I(t) sin(theta_i)

How well they line up is the synchrony ρ, from 0 to 1, which stands for the strength of beta. Their average phase is ψ. The paper fits
the model to 13 rats, three times each, and prints all 39 sets of values; they're in `params.py`.

It's a model of a rhythm, not of a circuit: there's no STN, GPe or cortex in it, only a beat that pulses can strengthen, weaken, speed
up or slow down.

## Scores so far

The paper describes how its simulated networks respond to pulses at different phases. We asked whether ours do the same.
The paper adjusted its pulse size to match the change in beta power seen in the rats. We didn't find the size itself, and we haven't
opened the recordings, so we ran five sizes and show them all. We can't say which column is the paper's case.

We settled how to score before any scored run of the two tables below. A check passes when its whole 95% interval is on the side the
paper describes, on all three seeds. Where it doesn't, the table says on how many seeds it did.

**One network per rat** (20 of 30 pass). The fit with the smallest printed error for each of the 13 rats, in 12 blocks of 5 s off and
20 s on, at eight target phases.

| What we looked for | 0.005 rad | 0.01 | 0.02 | 0.05 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| strengthens most near phase 0, weakens most near π (within 45°) | yes | yes | yes | yes | yes |
| amplitude curve goes with the phase curve's negative slope: correlation R below 0 | yes | yes | yes | yes | yes |
| the same, R below -0.8 | 0 of 3 | 0 of 3 | yes | 0 of 3 | 0 of 3 |
| strengthening is larger than weakening | 0 of 3 | 2 of 3 | 2 of 3 | yes | yes |
| weakening fades at the lowest synchrony | 2 of 3 | yes | yes | yes | yes |
| strengthening fades at the lowest synchrony | 2 of 3 | yes | yes | yes | 2 of 3 |
| *our R, mean of the seeds* | -0.39 | -0.75 | -0.89 | -0.80 | -0.66 |

**From no coupling to strong coupling** (15 of 20 pass). One network with the median of the 39 fits, while the coupling K goes from 0 to
8 times the value where synchrony starts, in 24 blocks per point.

| What we looked for | 0.005 rad | 0.01 | 0.02 | 0.05 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| weakening at K = 0 is under half of what it is at middle coupling | 2 of 3 | yes | yes | yes | yes |
| weakening at the strongest coupling is under half | 2 of 3 | yes | yes | yes | yes |
| strengthening at the strongest coupling is under half | yes | yes | yes | yes | yes |
| at K = 0, strengthening is larger than weakening | 0 of 3 | 0 of 3 | 1 of 3 | yes | yes |

How to read them:

- **The counts aren't a grade.** The checks share simulations, so they aren't independent, and the two R rows are the same number against
  two limits.
- **R below -0.8 is our limit.** The paper reports a correlation above 0.8 in size for all its rats but one, and we applied that to the
  model. At 0.005 and 0.1 rad our R is clearly weaker than that on all three seeds, and at 0.01 rad on one. At 0.05 rad it's too close
  to the limit to call. Noisy curves at small pulses, and a lopsided phase curve at 0.1 rad, may be why. We haven't tested either.
- **Outside that row, every miss is an effect too small to tell from none.** Its interval includes 0, and it is never clearly on the other side.
- **The sign of R depends on a choice of ours.** We count a phase advance as positive. Counting a delay as positive
  flips every R, and then neither R row would pass at any size.
- **Not scored yet:** how the effect of a whole block changes with the synchrony before it (Fig. 6G). The two rows on fading use single
  pulses (Fig. 6I).
- **We'd had a look first.** Before settling the rules we ran a short trial on another seed, and a simplified version of the network had
  shown R to be strongest at 0.02 rad. We picked no size because of it.

**Without pulses** (2 of 2 pass, on every seed). All 39 networks are barely synchronized: the highest mean synchrony is 1.17 times the
level of 200 unconnected oscillators (0.063), against our limit of 2. A rat's three fits also give similar synchrony: they vary by at
most 5.6%, against our limit of 7.6%. Both nearly follow from the printed values, so they check our code more than the model.

**The runs:** December 25 and 26, 2026, in double precision, on seeds 101 to 103. Since then only comments, names and file locations
have changed in the code they use. On 8 processor threads, one seed of either table took about 8 to 10 minutes:

```python
from adapters.mirkhani2025_panels import blocks, coupling, fits

shared = {"noise": "wiener", "pulse_sizes_rad": [0.005, 0.01, 0.02, 0.05, 0.1], "off_s": 5.0, "on_s": 20.0,
          "pulse_window_s": 0.01, "chunk": 64, "workers": 8}      # "workers" doesn't change the numbers, "chunk" does
if __name__ == "__main__":
    rats = blocks({**shared, "blocks": 12, "settle_s": 1.0, "bins": 10}, seed=101)["features"]
    sweep = coupling({**shared, "blocks": 24, "settle_s": 3.0,
                      "K_over_critical": [0, 0.25, 0.5, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 5, 8]}, seed=101)["features"]
    quiet = fits({"noise": "wiener", "realizations": 10, "settle_s": 1.0, "record_s": 20.0, "chunk": 65}, seed=101)["features"]
    for table in (rats, sweep, quiet):
        print(dict(zip(table["x"], table["y"])))
```

## Try it

```python
from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.parkinsons.mirkhani2025 import PhaseLocked
from plants.parkinsons.mirkhani2025 import ControlledPlant

plant = ControlledPlant({"subject": "mc031"}, seed=0)     # one rat's fit
controller = PhaseLocked(SignalNeed("beta_phase", "rad"), target_rad=3.14159, cycle_s=plant.params.cycle_s,
                         amplitude=0.05, control_period_s=plant.params.dt, amplitude_units="rad")
trace = Adapter(controller, plant).run(5.0, seed=0)
```

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| pulse size (it was matched to the rats' change in beta power) | no default; our comparisons run five sizes, the same for every rat |
| pulse shape | an impulse within one 0.5 ms step |
| units of the fitted values | rad/s, which puts every rat at 34 to 40 Hz; rad/s^0.5 for the noise |
| how the noise value σ enters a step | σ√dt, so D = σ²/2. With that, the distance to where synchrony starts equals the table's "Deviation" column in all 39 rows. `noise="per_step_dt"` uses σ dt instead: on the one seed we tried, it passes neither check without pulses |
| starting phases, settling time | spread evenly at random; 1 s, or 3 s in the coupling sweep |
| which of a rat's three fits is the "best fit" | the one with the smallest printed error. The three errors are close |
| which cycle the 80% wait refers to | the cycle at the network's center frequency |
| what counts as crossing the target | moving forward past it between two steps |
| the values behind the coupling sweep | the median fit, changing K only; "middle" is 0.9, 1 and 1.1 times the value where synchrony starts |

## Files

| File | Holds |
| --- | --- |
| `params.py` | the 39 printed fits, and where each value is in the paper |
| `model.py` | `KuramotoNetwork`, many copies at once, and the paper's reduced model (Eq. 4 and 5) |
| `controlled.py` | `ControlledPlant`, the shared `Plant` interface: signals `beta_signal`, `beta_phase` and `synchrony` |

[`adapters/mirkhani2025_panels.py`](../../../adapters/mirkhani2025_panels.py) runs the comparisons, and the controller is in
[`controllers/parkinsons/mirkhani2025/`](../../../controllers/parkinsons/mirkhani2025/README.md). Tests: `test_mirkhani2025.py` here, and
`test_mirkhani2025_controller.py` and `test_mirkhani2025_panels.py` in `tests/`. They check the code, not the paper's results.
