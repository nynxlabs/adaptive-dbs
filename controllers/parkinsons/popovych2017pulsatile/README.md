# controllers/parkinsons/popovych2017pulsatile

Linear and nonlinear delayed feedback, as a smooth current or as pulses (Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017, PLOS ONE
12:e0173363, CC BY 4.0), written from the paper and its supplement. **It runs, and hasn't been compared with the paper yet:** only the network
without stimulation is scored, on [the circuit's page](../../../plants/parkinsons/popovych2017pulsatile/README.md#where-it-stands).

`DelayedFeedback` computes the paper's stimulation signal from x, the filtered LFP, with y(t) = x(t - T/4) and T the LFP's mean period:

| `law` | Signal |
| --- | --- |
| `"ldf"` | K (x(t - tau) - x(t)), Eq. 6 |
| `"ndf"` | K (x(t - tau) (x² - y²) + 2 x y y(t - tau)), Eq. 7 |

The circuit decides what the signal drives: the current itself, or the size of the next pulse. K, `tau_s` and `period_s` have no defaults.

With `calibration=Calibration()`, linear feedback finds its own K and tau: both grow from 0 while the LFP is too strong (Eq. 8 and 9). We read
the time in those equations as ms.

`log` keeps the amount of stimulation per control period, and `path` how K and tau moved.

Tests: `tests/test_nonlinear_delayed_feedback.py`.
