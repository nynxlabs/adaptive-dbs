# controllers/parkinsons/fleming2023

> **in progress. a difference here may well be ours, not the paper's.**

The parts we have so far of Fleming, Senneff & Lowery, "Multivariable closed-loop control of deep brain stimulation for Parkinson's
disease" (2023, J Neural Eng 20:056029, CC BY 4.0, [doi](https://doi.org/10.1088/1741-2552/acfbfa)). The paper treats two symptoms
in turn: tremor while the muscle rests, and slowness and stiffness while it moves. It tells which is which from the muscle's electrical activity
(EMG). When the stimulation gets stronger than a set limit, a second loop makes each pulse longer, so the strength can come back down.

**State: parts only. The controller is built and nothing has been compared with the paper yet.** We've tested it on made-up signals.
The paper's circuit isn't here, and no circuit here records the muscle's EMG and force, so we have no scores.

| Part | State |
| --- | --- |
| the controller, `MultivariableController` (§2.1–2.2, Tables 1 and 2) | built: two proportional–integral (PI) controllers of amplitude that take turns, and a third on pulse width |
| muscle force from spike times (Eq. 11 and 12) | built: [`plants/parkinsons/fleming2023/`](../../../plants/parkinsons/fleming2023/README.md) |
| the paper's two scores, mean error and mean power (Eq. 13 and 14) | built: `adapters/scenarios/fleming2023.py` |
| the 100 motoneurons (§2.3.2) | not built: we didn't find the equations of their currents, several constants or the size of their noise |
| the EMG (§2.3.4) | not built: we didn't find the 100 waveforms it's made from |
| the inputs that set off tremor and beta (§2.3.5–2.3.6) | not built: we didn't find their size, shape or timing |
| the brain circuit, adapted from Fleming, Dunn & Lowery 2020 | we have [the 2020 circuit](../../../extras/fleming2020/README.md), which takes changes in amplitude only. It would also need pulse width, beta in µV rather than mV, and its connections checked against this paper's |

Everything here comes from the paper and its supplement. We haven't looked for the authors' code.

## What you can use now

- **The controller**, on any circuit that reports the three levels below and lets it set amplitude, pulse width, frequency and on/off. With `only="beta"` or
  `only="tremor"`, one PI runs alone and reads just its own signal.
- **The force stage**, on spike times from any pool of motoneurons. It hasn't been compared with anything yet, and
  [its scale for fast firing is still open](../../../plants/parkinsons/fleming2023/README.md), so don't rest a result on it.
- **The two scores**, on any biomarker and any pulses in mA.

| The controller reads | What it is |
| --- | --- |
| `beta_arv`, µV | size of the STN's 22–30 Hz signal: mean absolute value over the last 100 ms |
| `tremor_arv`, a.u. | the same for the 4–6 Hz part of the muscle force, over 500 ms |
| your `emg` signal | the same for the EMG, over 500 ms |

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the EMG level that counts as moving | a required argument, `emg_threshold` |
| where the amplitude stops as one controller hands over to the other | 0 mA, falling 3 mA in 250 ms; then the next one starts |
| what happens if the muscle changes again on the way down | it finishes, then starts whichever controller fits at that moment |
| what the incoming controller remembers | nothing: it starts from zero |
| when exactly the sum of past errors pauses at a limit | only while the error pushes further past it |
| the mean amplitude before 1000 ms have passed | the mean so far |
| how the second loop handles a handover | it carries on |
| the filters behind the three levels | left to the circuit |
| how the force in mN relates to the tremor target in a.u. | left to the circuit |

Tests: `tests/test_fleming2023_controller.py` and `plants/parkinsons/fleming2023/test_force.py`, on made-up inputs.

## Try it

One call by hand every 20 ms, with made-up levels: two seconds at rest with some tremor, then two seconds of moving with some beta.

```python
import numpy as np
from adapters import Observation, SignalNeed
from controllers.parkinsons.fleming2023 import MultivariableController

controller = MultivariableController(emg=SignalNeed("emg_arv", "a.u."), emg_threshold=1.0, amplitude_limit_mA=1.25)
for i in range(200):
    moving = i >= 100
    levels = {"beta_arv": 1.0 if moving else 0.5, "tremor_arv": 15.0 if moving else 30.0, "emg_arv": 2.0 if moving else 0.0}
    now = Observation(i * 0.02, (i + 1) * 0.02, {name: np.array([x]) for name, x in levels.items()}, {})
    command = controller.act(now)
    if i % 20 == 19:
        print(f"{now.t_end_s:.1f} s: {command.amplitude:.2f} mA, {command.pulse_width_ms * 1000:.0f} us")
```
