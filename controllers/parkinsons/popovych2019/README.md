# controllers/parkinsons/popovych2019

On-off DBS and pulsatile linear delayed feedback (Popovych & Tass 2019, Sci Rep 9:10585, CC BY 4.0), written from the
paper and its supplement. **It runs, and hasn't been compared with the paper yet:** the runs that stimulate are on hold. Only the network
without stimulation is scored, on [the circuit's page](../../../plants/parkinsons/popovych2019/README.md#where-it-stands).

`PulsatileFeedback` picks one amplitude per pulse. Its four modes are the paper's:

| Mode | Amplitude | Settings |
| --- | --- | --- |
| cDBS | constant, K | `signal="constant"` |
| aDBS | the same, switched on and off | `signal="constant", thresholds=(on, off)` |
| cpLDF | K (x(t - tau) - x(t)), with x the filtered LFP | `signal="ldf", tau_s=...` |
| apLDF | the same, switched on and off | `signal="ldf", tau_s=..., thresholds=(on, off)` |

The adaptive modes switch on when a local maximum of x rises above one level, and off when one falls below the other
(`LocalMaximumSwitch`). K, the ramp time and, for feedback, the delay have no defaults. `log` keeps the time on and the amount of
stimulation, per pulse period.

It runs on any plant that records such a signal and takes a signed amplitude once per pulse. What we chose where we didn't
find a setting is on [the circuit's page](../../../plants/parkinsons/popovych2019/README.md#what-we-couldnt-find-in-the-paper-and-what-we-chose).

Tests: `tests/test_popovych2019_controller.py`.
