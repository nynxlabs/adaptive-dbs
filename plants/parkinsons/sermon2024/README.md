# plants/parkinsons/sermon2024

> **in progress. a difference here may well be ours, not the paper's.**

A model of evoked resonant neural activity (ERNA), the 200 to 400 Hz ringing that stimulating the subthalamic nucleus sets off. Over
minutes of stimulation its frequency falls, and this model explains the fall with synapses running out of vesicles, the packets of transmitter
they release. It's one population of 50 oscillators, from Sermon, Wiest, Tan, Denison & Duchet (2024), Neurobiology of Disease 199:106565
(CC BY 4.0, [doi](https://doi.org/10.1016/j.nbd.2024.106565)). We wrote it from the paper and its supplement, and haven't opened any code of theirs.

**State: being checked.** Our first scores are [below](#scores-so-far).

```
d theta_i = (omega_i + k_t mean_j f(theta_j - theta_i) + I_t sin(theta_i)) dt + zeta dW_i
dn/dt = (1 - n)/tau - p n at each pulse, for three vesicle pools      k_t = k_mu max(M n)
f(x) = f0 + f1 cos x + f2 sin x + f3 cos 2x + f4 sin 2x
```

Every constant is in `params.py` with the table it comes from. `SermonPlant` (`controlled.py`) gives the model the shared `Plant` interface: a
controller sets frequency, amplitude and on/off, and reads the signal (`erna`), its amplitude and the coupling left. The amplitude is relative
to the fitted stimulation (1 is about 3 mA). A change of frequency starts a new pulse train, with a pulse right away, so a controller that changes it very
often delivers more pulses than it asks for.

```python
from adapters.pairing import Adapter
from controllers.parkinsons.sermon2024 import ScheduledDBS
from plants.parkinsons.sermon2024 import SermonPlant

loop = Adapter(ScheduledDBS([(50, 150)], 130.0, control_period_s=0.1), SermonPlant())
trace = loop.run(150.0, seed=0)      # 50 s at rest, 100 s of stimulation
```

## Scores so far

**25 of 39 checks pass.** We wrote the checks down before any run, from numbers and statements printed in the paper's text and supplement. None
comes from reading a plot. How close is close enough was our choice. Each score is the mean of three seeds (0, 1, 2) with 15 trials each; the
altered models have 5 trials, and the long session is one seed with 3.

| Runs | Checks passed |
| --- | --- |
| 130 Hz for 100 s: how the frequency falls | 5 of 10 |
| 130, 150 and 180 Hz | 3 of 4 |
| weaker and stronger stimulation | 3 of 3 |
| short bursts after long stimulation | 2 of 2 |
| five sessions on and off, 20 minutes | 3 of 6 |
| 3 and 20 Hz | 4 of 5 |
| altered coupling and natural frequencies | 4 of 6 |
| two cells alone | 1 of 3 |

**What matches so far:** the frequency falls over 100 seconds of stimulation, and ends lower with stronger stimulation, and at 180 Hz than at 130 Hz. It climbs back
during bursts. Without vesicle depletion, 20 Hz stimulation doesn't bring out the fast activity.

**What we miss:**

| | Paper | Ours |
| --- | --- | --- |
| Resting peak | around 40 Hz | 184 Hz (76, 74 and 402 on the three seeds) |
| Frequency after 100 s at 130 Hz | 260 Hz | 281 Hz |
| How far it falls | 65 Hz, and we allow up to 98 | 98.4 Hz |
| Mean distance from the paper's curve (Eq. 7) | we allow 15 Hz | 28 Hz |
| Larger cluster against the rest, early | about 25 to 1 | 139 to 1 |
| Amplitude at 180 Hz, early | above the other rates | 0.002 below the highest |
| Sessions: highest end frequency | about 250 Hz, and we allow up to 275 | 277 Hz |
| Sessions: highest resting peak | about 40 Hz | 71 Hz |
| Sessions: back to rest | within about 1 s | up to 5 s |
| 3 Hz against 130 Hz | lower | higher: 486 against 281 Hz |
| Without the coupling function's first harmonic (f1 or f2) | little change | the resting peak moves by about 650 Hz on average, and hardly at all on one of the three seeds |
| Second low-frequency set (Table B), after 100 s | about the same as the main model | 75 Hz lower |
| Two cells at rest | about 20 Hz | 1,432 Hz |
| Two cells, settled | around 300 Hz | 382 Hz |

We're still looking for why. What we know about our side:

- **Our resting rhythm depends on the time step.** With the paper's 0.1 ms it's mostly near 75 Hz, and with 0.01 ms it's 392 Hz (one seed). With the
  finer step the frequency after 100 s is 264 Hz.
- **A cell's coupling to itself matters at rest.** We looked at this after the first scores, on fresh seeds (20 to 22), so it isn't scored. With it, which is what we
  score, the middle resting peak of 45 trials is 75 Hz, and two cells at rest run at 1,470 Hz. Without it, those are 31 Hz and -42 Hz. The frequency after 100 s is 281 Hz either way.
- **How the frequency is measured** moves our end value by about 4 Hz: 1 s windows read lower than 100 ms ones.
- **Two of our checks say little.** The distance from Eq. 7 also passes without any fall, since the search stays within 240 to 400 Hz. And the
  two cells pass "above 500 Hz when the current starts" because ours already run faster than that before it.
- The session times are ours, so they aren't the paper's.

The runs are from December 25, 2026, in double precision. To repeat the first one for a seed (15 trials of 150 simulated seconds, about a
minute and a half of processor time; the scores average seeds 0, 1 and 2):

```bash
uv run python -c "
from adapters.sermon2024_panels import fit
t = fit(dict(n_trials=15, workers=4, off_s=50, on_s=100), seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

The other runs use `frequency`, `amplitude`, `bursts`, `sessions`, `lowrate`, `variants` and `slice_` from the same file, with these settings:

| Runs | Settings |
| --- | --- |
| `frequency` / `amplitude` | as above, with `rates_hz=[130, 150, 180]` / `levels=[0.8, 1.0, 1.1]` |
| `bursts` | as above, with `n_bursts=20, n_pulses=10` |
| `sessions` (seed 0 only) | `n_trials=3, workers=3, windows_s=[[100, 200], [300, 400], [500, 600], [700, 800], [900, 1000]], total_s=1200, snr_db=20` |
| `lowrate` | as above, with `off_s=2` |
| `variants` | as above, with `n_trials=5, off_s=20` |
| `slice_` | as above, with `off_s=20` |

## One change of our own to the equations

Eq. 1 adds up the pull of all the cells. **We divide that sum by the number of cells**, the cell itself included (`norm="mean"`). We chose this from the size of the
paper's constants, before any run. Later we saw that the same group divides the sum this way in a close relative of this
model (Sermon, Starr, Denison & Duchet 2024, Brain Stimul 17:488). `norm="others"` leaves the cell itself out, and `norm="sum"` doesn't divide. We've done
the 130 Hz runs without dividing too. The scores above all divide.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the units of the constants | natural frequencies in Hz, the other rates in radians per second |
| starting phases | spread evenly at random over the circle |
| the exact frequency measure | the highest point of the spectrum in 100 ms windows, with a Hamming taper |
| when the sessions switch on and off, as numbers | five times 100 s on and 100 s off |
| how long stimulation lasts for the other rates, strengths and bursts | 100 s |
| how a constant current empties the vesicle pools | as 130 Hz pulses would on average |

The reserve pool's release probability is 0.00035, from Tables A and B. Not built: the coupling and response functions the paper takes from a Hodgkin-Huxley
model, and its fitting procedure. We use its fitted constants as they are.

The authors describe limits of their own model in section 4.4.1: responses don't fade between pulses or after stimulation ends.

Tests: `test_sermon2024.py` here and `tests/test_sermon2024_panels.py`. The paper's protocols and measures: `adapters/sermon2024_panels.py`.
