# controllers/parkinsons/rosenblum2020

Weakens a shared rhythm with a few short pulses per cycle, given only where they work best (Rosenblum 2020, Chaos 30:093131, read from
[arXiv:2006.14355v2](https://arxiv.org/abs/2006.14355v2)). Written from the paper, in our own words. It's **being checked**: our scores so far are on
[the circuit's page](../../../plants/parkinsons/rosenblum2020/README.md#scores-so-far), with [an example](../../../plants/parkinsons/rosenblum2020/README.md#try-it).

A damped oscillator and an integrator turn one measured signal into a phase and an amplitude as it comes in. Pulses go out near the phase
`theta0`, and with the opposite sign half a cycle later. Their strength follows the amplitude, so they fade as the rhythm does. The controller
finds `theta0` and the feedback strength by itself, one small step per cycle.

| File | Holds |
| --- | --- |
| `phase.py` | `PhaseDevice`, phase and amplitude from past samples (Eqs. 2-5) |
| `pulses.py` | the pulse shapes: rectangular, and balanced so no net charge is left behind |
| `vulnerable_phase.py` | `VulnerablePhaseController`, the firing rule (Eqs. 6-7) and the tuning (Eqs. 8-9) |

It knows nothing about the circuit, so it can drive any that gives one sample of a rhythmic signal per control period and takes a pulse
strength with a sign. Every setting is required, because the paper's values fit its own two models.

Our choices:

- **A cycle ends** each time the estimated phase has moved on by a full turn since stimulation began.
- **The rhythm's normal strength,** which sets the level where the search for `theta0` stops, is the mean amplitude over a stretch just before stimulation.
- **The pause between pulses** runs from the end of one to the start of the next.

We haven't built the paper's rules for making a rhythm stronger, because we didn't find all their settings.

Tests: `tests/test_rosenblum2020_controller.py`.

## Patents

[US 8,099,170](https://patents.google.com/patent/US8099170) (Medtronic) describes stimulating at several phases of a rhythm, measuring the response, and choosing a phase from it. The
self-tuning option here (`adapt`) also moves the phase based on the response. With a fixed phase, it doesn't.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
