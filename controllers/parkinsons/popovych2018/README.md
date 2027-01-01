# controllers/parkinsons/popovych2018

Multisite linear delayed feedback (Popovych & Tass 2018, Front Physiol 9:46, CC BY 4.0), written from the paper. **It runs, and hasn't been
compared with the paper yet.**

`MultisiteFeedback` turns one signal, the filtered LFP x, into four, one per stimulation site:

| | Sites 1 and 2 | Sites 3 and 4 |
| --- | --- | --- |
| direct (Eq. 7) | K x(t - tau_i) | the same, reversed |
| differential (Eq. 9) | K (x(t - tau_i) - x(t)) | K (-x(t - tau_i) - x(t)), with the delays of sites 1 and 2 |

The two delays are 11/8 and 9/8 of `tau_ms`, a quarter of it apart. It gives the signals per unit of K, one sample at a time.

It needs four smooth signals at once, which the shared interface doesn't carry, so it runs on board
[its circuit](../../../plants/parkinsons/popovych2018/README.md), and a command sets K. Only the smooth version is here.

Tests: `tests/test_multisite_feedback.py`.
