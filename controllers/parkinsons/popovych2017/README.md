# controllers/parkinsons/popovych2017

Pulsatile linear and nonlinear delayed feedback (Popovych, Lysyansky & Tass 2017, Sci Rep 7:1033, CC BY 4.0), written from the paper and
its supplement. **It runs, and hasn't been compared with the paper yet:** the runs that stimulate are on hold. Only the networks without
stimulation are scored, on [the circuit's page](../../../plants/parkinsons/popovych2017/README.md#where-it-stands).

`ScheduledFeedback` picks one amplitude per pulse from x, the filtered LFP:

| `signal` | Amplitude | Settings |
| --- | --- | --- |
| `"constant"` | K, steady high-frequency DBS | |
| `"ldf"` | K (x(t - tau) - x(t)), Eq. 6 | `tau_s` |
| `"ndf"` | K (x(t - tau) (x² - y²) + 2 x y y(t - tau)) with y(t) = x(t - T/4), Eq. 7 | `tau_s`, and `period_s` for T, the LFP's mean period |

`Schedule` holds K over time, as a ramp or in steps, since the paper raises K slowly. K and the delays have no defaults. `log` keeps K and the amount of
stimulation, per pulse period. The pause inside each pulse is the circuit's setting (`PulseShape(gap_ms=...)`).

Tests: `tests/test_scheduled_feedback.py`.
