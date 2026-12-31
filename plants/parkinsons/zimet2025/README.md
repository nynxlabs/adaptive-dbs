# plants/parkinsons/zimet2025

**In progress. A difference here may well be ours, not the paper's.**

**Where it stands: being checked.** Going off the paper and its supplement, this is
[how far we got](#how-it-compares-so-far).

The neurons of Zimet, Rajabi & Moehlis (2025, Front Netw Physiol 5:1646391, CC BY 4.0), who look for the
cheapest stimulus, within a limit on its size, that drives synchronized neurons apart. Built from the paper
and its supplement; we haven't opened its authors' code. It's a general model of oscillating neurons, with
parkinsonian synchrony as the motivation: nothing in it is fitted to the basal ganglia.

| File | Holds |
| --- | --- |
| `params.py` | every constant with its place in the paper |
| `neurons.py` | the Hodgkin-Huxley neuron and its two-variable reduction; `cycle()` finds the unforced orbit and its phase response curve |
| `pairs.py` | two identical phase neurons under one repeated stimulus, and the growth rate of their difference |
| `population.py` | 100 coupled, noisy reduced neurons, and the Kuramoto order parameter R |
| `controlled.py` | `ZimetPlant`, the population behind the shared `Plant` interface |

The stimulus itself comes from
[controllers/parkinsons/zimet2025](../../../controllers/parkinsons/zimet2025/README.md). A neuron
hands it its response curve as a `PhaseResponse` (`adapters/phase_response.py`).

```python
from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, optimal_stimulus, staircase
from plants.parkinsons.zimet2025 import AMPLITUDE_UNITS, MEAN_V, PopulationConfig, ZimetPlant, reduced_cycle

best = optimal_stimulus(reduced_cycle().phase_response(), beta=9.0, u_max=1.5)
controller = EventTriggeredStimulus(staircase(best.u, best.duration_ms, 0.05), signal=SignalNeed(MEAN_V, "mV"),
                                    threshold=-30.0, amplitude_units=AMPLITUDE_UNITS, control_period_s=5e-5,
                                    trigger="crossing")
trace = Adapter(controller, ZimetPlant(PopulationConfig(), max_current=1.5)).run(0.35, seed=0)
```

## What we couldn't find in the paper, and what we chose

- **The response curves' scale.** The paper computes them with XPP; we didn't find the coefficients. We solve
  the adjoint equation ourselves and give Z in radians per ms and uA/cm², as the paper's Eq. 1 needs, with phase 0
  at the voltage peak. The constant term is kept on top of the first 10 (or 200) Fourier terms.
- **How long a pair runs.** The growth rate is fitted over the first half of an interval whose length we
  didn't find in the text. `run_pair` stops when the difference stops growing or passes pi; a fixed number of
  cycles is an option.
- **Noise and integration.** We didn't find an integrator or a step. We read the noise as white, with
  Euler-Maruyama at 0.01 ms. `noise="per_step"` takes the printed formula literally instead.
- **The population's beta.** We use 9, the value the paper gives for this neuron's pairs.
- **The trigger.** We read it as an upward crossing of -30 mV; `trigger="above"` is the other option.
- **What a spike is.** A voltage peak above 0 mV sets the phase; upward crossings of 0 mV are counted. A
  neuron that doesn't spike within three periods has no phase and is left out of R, and counted.
- **The stimulus as a staircase.** Commands hold for 0.05 ms, each carrying the stimulus's mean over that time.
- **The largest current** the plant accepts is yours to give: the paper's limit belongs to the stimulus.

## How it compares so far

We wrote down what counts as a match before any run, from numbers printed in the text and tables. Nothing was tuned
to pass.

| What | Checks passed |
| --- | --- |
| Neuron pairs (Tables 1-4, Figs. 2-5) | 28 of 39 |
| Large beta (Fig. 6) | 8 of 8 |
| Population of 100 (Figs. 7-11) | 9 of 9 |

**Pairs.** The paper gives two growth rates for each stimulus: one calculated from the stimulus (`Λ_calc`, we
allowed 2%) and one fitted to a simulated pair (`Λ_fit`, we allowed 5%). All 12 calculated rates are within 0.7%. Of
the fitted ones, 2 of 12 pass with our rule for how long a pair runs. That rule lets three of the four curves run
for 34 to 100 cycles, and by then the difference has mostly stopped growing. We had also planned two fixed lengths:
with 6 cycles 8 of 12 pass (34 of 39 in all), and with 10 cycles 4 of 12 (30 of 39). Our score stays the one from
the rule we chose first. The 13 checks on trends and shapes all pass.

| Curve, `u_max` | `Λ_calc`, paper | ours | `Λ_fit`, paper | ours | ours, 6 cycles |
| --- | --- | --- | --- | --- | --- |
| sinusoidal, 0.5 | 0.126 | 0.1252 | 0.114 | 0.1107 | 0.1203 |
| sinusoidal, 0.35 | 0.102 | 0.1016 | 0.0937 | 0.0903 | 0.0990 |
| sinusoidal, 0.2 | 0.0621 | 0.0619 | 0.0583 | 0.0553 | 0.0611 |
| SNIPER, 0.5 | 0.123 | 0.1236 | 0.122 | 0.0110 | 0.1193 |
| SNIPER, 0.35 | 0.101 | 0.1013 | 0.103 | 0.0096 | 0.0993 |
| SNIPER, 0.2 | 0.0618 | 0.0619 | 0.0626 | 0.0063 | 0.0616 |
| Hodgkin-Huxley, 0.4 | 0.0243 | 0.0243 | 0.0239 | 0.0020 | 0.0238 |
| Hodgkin-Huxley, 0.3 | 0.0222 | 0.0222 | 0.0221 | 0.0021 | 0.0217 |
| Hodgkin-Huxley, 0.2 | 0.0172 | 0.0172 | 0.0163 | 0.0025 | 0.0169 |
| reduced, 2.5 | 0.227 | 0.2256 | 0.219 | 0.0202 | 0.2067 |
| reduced, 1.5 | 0.172 | 0.1709 | 0.160 | 0.0164 | 0.1647 |
| reduced, 0.5 | 0.0625 | 0.0623 | 0.0655 | 0.0117 | 0.0611 |

The other miss is the Hodgkin-Huxley neuron's period: 14.638 ms in ours, 14.56 in the paper (we allowed 0.01). We're
still looking for why. The reduced neuron's is 11.846 ms, against 11.85.

**Population.** One check asks that R is at least 0.5 without a stimulus. The other eight only ask for an order:
less synchrony with the stimulus than without, more cycles and more synchrony at `u_max` 0.5 than at 1.5 or with no
limit, and more energy as `u_max` grows. Passing them is a weaker test than matching a number. Our means over 100
runs of 350 ms:

| | No stimulus | `u_max` 0.5 | `u_max` 1.5 | No limit |
| --- | --- | --- | --- | --- |
| Synchrony R (1 = all in step) | 0.89 | 0.76 | 0.61 | 0.56 |
| Stimulus cycles | 0 | 12.5 | 5.5 | 4.5 |
| Energy, ∫u² dt | 0 | 16.1 | 41.0 | 55.9 |

The paper's energies are in a plot (Fig. 10) that a person hasn't read off yet, so we don't compare them here.

The same 9 checks also pass with two of our choices changed, so they can't tell these readings apart:

- `trigger="above"`: R moves by less than 0.01, energy goes up by 5 to 20%.
- `noise="per_step"`: a large change. At our 0.01 ms step the noise is ten times smaller, R is 1.00, 0.95, 0.88 and 0.73
  in the table's order, and energy with no limit is 220.

**Settings.** `adapters/zimet2025_panels.py`, float64. Pairs and large beta: `{"steps": 4000, "cycles": "saturation"}`,
nothing random. Population: `{"steps": 4000, "beta": 9.0, "dt_ms": 0.01, "noise": "white", "trigger": "crossing"}`, seed 1
(random streams 100 to 199, the same for every stimulus). The runs are from december 25 and 26, 2026. Since
then the code has changed in one place: `staircase` now trims rounding of about 1e-14, so a stimulus never passes its limit.

## Tests

`test_zimet2025.py`, `tests/test_zimet2025_controller.py` and `tests/test_zimet2025_panels.py` check the code, not the
paper's results:

```bash
uv run pytest -q plants/parkinsons/zimet2025 tests/test_zimet2025_controller.py tests/test_zimet2025_panels.py
```
