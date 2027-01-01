# controllers/parkinsons/sermon2024

The stimulation protocols of Sermon, Wiest, Tan, Denison & Duchet (2024, Neurobiology of Disease 199:106565, CC BY 4.0,
[doi](https://doi.org/10.1016/j.nbd.2024.106565)), on the shared interfaces (`adapters/`). They don't read the brain: they switch on and off at set times.

- `ScheduledDBS` stimulates with fixed settings during a list of time windows, and is off in between (section 2.7).
- `burst_windows` makes the windows for short bursts, like the paper's 10 pulses every second (section 3.5).

It runs on [the paper's own circuit](../../../plants/parkinsons/sermon2024/README.md). That page has the scores so far.
Tests: `plants/parkinsons/sermon2024/test_sermon2024.py`.
