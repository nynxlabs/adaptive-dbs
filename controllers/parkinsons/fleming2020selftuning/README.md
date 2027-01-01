# controllers/parkinsons/fleming2020selftuning

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** We've scored the paper's Table 2, [below](#where-it-stands). It runs on
[the Fleming, Dunn & Lowery 2020 circuit](../../../docs/parkinsons.md#fleming-dunn--lowery-2020).

The self-tuning controller of Fleming, Orłowski, Lowery & Chaillet (2020, CC BY), written from the paper
only. `licenses.yaml`: `controller.fleming2020selftuning`. The folder name keeps it apart from
Fleming, Dunn & Lowery 2020, the circuit it runs on ([`extras/fleming2020/`](../../../extras/fleming2020/README.md)).

`SelfTuningController` (`self_tuning.py`) follows Eq. (9): amplitude mu = theta x beta ARV, with the
gain theta adapting (tau_theta dtheta/dt = half-wave rectified error - sigma theta), or held fixed
(their proportional comparators), or 0 (DBS off). It logs theta and mu every call (`last`).

tau_theta = 0.1 s and sigma = 0.00875 are the paper's values. What we chose where we couldn't find a value
is in the docstring of `self_tuning.py`. The scenarios and measures are in
`adapters/scenarios/fleming2020_selftuning.py`.

## Where it stands

Table 2 has three scenarios of 130 s. In the first the target changes, in the second beta does, and in the
third the electrode's impedance. Each compares self-tuning with fixed gains (P7 is a gain of 7 mA/µV). We ran
all of it on the [GPU version](../../../extras/fleming2020/twin/PARITY.md) of the circuit, with 16 seeds.

**All 13 of our checks on the order of the controllers pass, on each of the 16 seeds. The sizes mostly don't
match yet.** The checks were written before the runs, and they ask about order only: which controller leaves
less error, which uses more power, and whether each leaves less error than no stimulation. Of the ten errors, five are within half to double the printed value.

Error, in % of the same seed's run without stimulation, and power, in µW. Ours are means over the seeds,
with the sd in brackets:

| Scenario | Controller | Error, paper | Error, ours (half-wave) | Error, ours (signed) | Power, paper | Power, ours |
| --- | --- | --- | --- | --- | --- | --- |
| 1, target | self-tuning | 7.9 | 8.7 (0.8) | 18.3 (0.9) | 11.0 | 11.8 (0.2) |
| | P7 | 20.6 | 45.6 (2.1) | 50.9 (2.0) | 6.9 | 6.2 (0.1) |
| | P10 | 14.9 | 34.5 (2.1) | 41.5 (2.0) | 9.3 | 9.6 (0.1) |
| | P26 | 18.9 | 15.0 (2.0) | 25.2 (2.0) | 28.2 | 17.7 (0.2) |
| 2, beta | self-tuning | 8.6 | 15.0 (0.6) | 29.1 (1.2) | 17.9 | 10.3 (0.3) |
| | P10 | 26.6 | 31.6 (2.2) | 40.6 (2.3) | 6.6 | 5.9 (0.1) |
| | P40 | 5.0 | 6.5 (0.8) | 28.2 (1.0) | 34.8 | 19.4 (0.1) |
| 3, impedance | self-tuning | 6.5 | 40.9 (1.7) | 43.8 (1.8) | 11.2 | 13.0 (0.2) |
| | P10 | 23.0 | 61.3 (2.2) | 62.5 (2.2) | 6.2 | 7.2 (0.1) |
| | P40 | 4.0 | 38.9 (1.9) | 42.6 (1.9) | 27.7 | 14.3 (0.1) |

How to read it:

- **We lead with the half-wave error, and chose it late.** It counts only beta above the target, like the
  error the controller itself uses. We first scored the signed error, which also counts beta below the target.
  We switched after seeing that half-wave comes closer, so the closer fit is no evidence for it. With
  the signed error, two of ten are within half to double.
- **Furthest off:** every error in scenario 3, P7 and P10 in scenario 1, and the power of the high gains (P26
  and P40), which is 37 to 48% below the printed one. Self-tuning's power in scenario 2 is 43% below.
- **P26 and P10 in scenario 1:** the paper's error is higher for P26, ours is lower on all 16 seeds. None of our
  13 checks asks about that pair.
- **The 3 mA limit is our choice,** taken from the circuit's paper. In scenario 3 it keeps P40 at 19.0 µW or less.
- **More seeds change little.** Another 32 move every signed error by 1.1 points at most, and every power by 2%.

We also changed our settings one at a time to see which ones matter: [gap tests](../../../extras/fleming2020/twin/studies/README.md#gap-tests).
None of them has been adopted.

## Patents

The application [US 2024/0374899](https://patents.google.com/patent/US20240374899A1) (Newronika) describes a rule that sets stimulation from a
signal, and a second rule that tunes the first. This controller also has two such layers.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
