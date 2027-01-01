# controllers/parkinsons/biswas2024

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** We've scored the paper's controller comparison, [below](#where-it-stands). It runs on
[the Fleming, Dunn & Lowery 2020 circuit](../../../docs/parkinsons.md#fleming-dunn--lowery-2020).

Two controllers from Biswas & An (2024), [arXiv 2407.17756](https://arxiv.org/abs/2407.17756), written from the paper only.
Each works like a simple artificial neuron that fires when beta is high. They use the shared interfaces
(`adapters/interface.py`): every control period they read beta and set the stimulation current. `licenses.yaml`:
`controller.biswas2024`.

| Module | Controller | Source |
| --- | --- | --- |
| `lif.py` | `LifController.on_off(...)`: the current rises while beta is above the target and holds below it. `LifController.dual(...)`: rises above the upper target, falls below the lower one, holds between. | Eq. (1)-(2) and Tables 1-2 |

The comparison (no stimulation, a constant 2.5 mA, and both controllers, 30 s each) and its measures are in
`adapters/scenarios/biswas2024.py`. On the Fleming circuit it runs through `extras/fleming2020/biswas2024_panel.py`.

## Settings

From the paper: tau_m = 5, R = 0.5 Ω, I = 5 mA, target 0.104 µV (on-off), targets 0.104 and 0.05207 µV (dual), current 0 to 3 mA.

We chose these, because we didn't find them in the paper. Each is an argument you can change:

- **How fast the current climbs** (`law`, `tau_m_s`). We read Eq. (2) as the speed at which the current moves while the
  neuron fires, and tau_m in seconds. That gives a steady climb of about 1 mA/s.
- **How the dual controller's current falls** (`decrease`). It can ramp down as fast as it climbs (`"ramp"`, the default
  and our first reading) or drop to zero at once (`"reset"`). We ran both.
- **The start** (`amp_start_mA`): 0 mA. **The update period** (`control_period_s`): 20 ms, as in the circuit's own paper.
- **How beta is driven:** constant, at the circuit's default level.

Later, a maintainer traced the currents in the paper's Figs. 6 and 7 by hand. Two things differ from our first reading:

- In Fig. 7 the dual controller's current drops straight to about zero, every time it falls. So `"reset"` is closer to the figure.
- The climbs get faster with time: from about 1 to 4 mA/s in Fig. 7, and from about 1 to 2.5 mA/s in Fig. 6. Ours climb at a
  steady speed. None of our runs climbs faster with time yet, so we don't know what that would change.

## Where it stands

Seeds 0 to 9 on the original circuit, 30 s each, counted from the moment stimulation starts. Ours are means, with
the sd over the seeds in brackets. The paper's are its printed numbers.

| | | Constant 2.5 mA | On-off | Dual, drops to zero | Dual, ramps down |
| --- | --- | --- | --- | --- | --- |
| Error, % of no stimulation | paper | 0.13 | 11 | 30 | 30 |
| | ours | 0.60 (0.29) | 5.5 (1.6) | 63.9 (6.5) | 7.9 (1.8) |
| Power, % of constant stimulation | paper | 100 | 81 | 44 | 44 |
| | ours | 100 | 97.3 (3.9) | 14.0 (1.0) | 50.1 (5.5) |
| Efficiency, %/µW | paper | 1.8 | 6.5 | 8.57 | 8.57 |
| | ours | 1.09 (0.02) | 1.03 (0.12) | 25.9 (2.3) | 3.45 (0.40) |

**On the mean of the ten seeds, 16 of our 18 checks pass:** 7 of 8 for the on-off controller, 6 of 7 for the dual one and 3 of 3 for
[our beta readout](../../../adapters/beta_arv.py). We wrote all but one of them before the first run, and chose to score
the mean after the runs. Most ask about
order and limits, not about sizes. The two that fail both ask whether on-off is more efficient than constant
stimulation. One seed at a time, each controller passes all its checks on 2 of 10. The dual's checks use the version that ramps
down. With the drop, the same 6 of 7 pass on the mean.

What agrees with the paper so far:

- **The order of the errors,** on 10 of 10 seeds with either way of falling: constant stimulation lowest, then on-off, then dual.
- **The dual controller uses the least power and is the most efficient,** on 10 of 10 seeds with either way of falling.

What's still different:

- **The dual controller's sizes.** With the drop, our power is lower and our error and efficiency are higher. With the
  ramp, the power is close, and the error and the efficiency are lower.
- **On-off power.** Ours climbs to 2.67 mA (sd 0.08) and holds there, so it uses almost as much as constant stimulation, and
  more than it on 2 of 10 seeds.
- **On-off efficiency.** Ours is 0.94 times that of constant stimulation. The paper's is 3.61 times.

Choices in the scoring that matter:

- **The error counts only beta above the target.** That's our change to Eq. (3). Counting both sides, ours are 13.6
  (constant), 24.0 (on-off), 65.1 (dual, drop) and 15.1% (dual, ramp). Then the order above holds on 10 of 10 seeds with the drop and on
  none with the ramp.
- **Efficiency is the beta that's left, per µW.** Counting the beta removed instead, ours are 3.0, 3.2, 3.5 (drop) and 4.8 (ramp).
  Then the dual controller is the most efficient on 6 of 10 seeds with the drop and on all 10 with the ramp.
- **We average all 30 s.** Leaving out the first 10 s, the error is 0.16% for constant stimulation and 0.01% for on-off, and on-off
  uses 110.6% of the power.
- **Our beta readout was fitted.** We chose its filter settings so that it gives the beta values stored in the authors' open dataset
  (PESD, CC0). These runs use the circuit's own readout instead.

We also changed our settings on the GPU version of the circuit, among them the strength of the beta drive, the speed of the climb, and beta in
bursts: [what happened](../../../extras/fleming2020/twin/studies/README.md#biswas--an-2024). None of them has been adopted.

## Run it

Install [the circuit](../../../extras/fleming2020/README.md#install) first. One run takes hours, so start them side by side, one process for
each controller and seed (`off`, `open_loop`, `onoff_lif`, `dual_lif`, and `dual_lif_reset` for the drop). The second command prints our rows of
the table once all five are there for each seed:

```bash
uv run python -m extras.fleming2020.biswas2024_panel --only onoff_lif --seed 0
uv run python -m extras.fleming2020.biswas2024_panel --table 0-9
```

## Patents

- **The dual controller:** [US 10,864,368](https://patents.google.com/patent/US10864368) (Medtronic) describes keeping beta between two bounds that are set in a certain way. Ours are the
  paper's two fixed numbers.
- **The on-off controller:** the application [US 2025/0194986](https://patents.google.com/patent/US20250194986A1) (Newronika) describes acting when beta reaches a threshold measured off medication. Ours is
  the paper's fixed number.
- The application [US 2023/0191130](https://patents.google.com/patent/US20230191130A1) (Purdue University) describes, in broad terms, watching for
  abnormal activity and answering with stimulation of more than two levels.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
