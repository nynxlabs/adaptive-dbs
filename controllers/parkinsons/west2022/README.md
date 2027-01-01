# controllers/parkinsons/west2022

Phase-locked stimulation during beta bursts (West, Magill, Sharott, Litvak, Farmer & Cagnan 2022, PLOS Comput Biol 18:e1009887, CC BY 4.0),
written from the paper and its supplement. It's **being checked**: so far we've scored only how well it estimates the phase, on
[the circuit's page](../../../plants/parkinsons/west2022/README.md#scores-so-far). Its effect on the circuit hasn't been run yet.

Every 25 ms it looks at the last 3 s of one signal. When beta (14 to 21 Hz) gets stronger than a threshold, it stimulates for 500 ms with an 18 Hz sine
wave, held at a chosen phase from the rhythm it reads. Then it rests for at least 500 ms.

- `PhaseLocked` is the controller. The amplitude and the threshold have no defaults. `envelope_threshold` gets the threshold from a recording without
  stimulation, as in the paper. `policy="fixed_phase"` is one of the paper's control conditions: the same trigger, but the wave ignores the
  rhythm's phase.
- `Playback` is the other one: it repeats the commands of an earlier run.

It sends a phase (`StimCommand.phase_rad`), so it needs a circuit that takes a sine wave.

Our choices: it finds the last zero crossing by drawing a straight line between samples, it looks for one up to the present moment, and it waits for a
full 3 s of signal before it first stimulates. The threshold comes from the whole recording, while the live strength is read close to the end of its
window, where it comes out about a third lower on a steady sine wave. So it triggers less often than the threshold alone suggests.

Tests: `tests/test_west2022_controller.py`.
