# controllers/parkinsons/bahadori2023

> **in progress. a difference here may well be ours, not the paper's.**

The controller of Bahadori-Jahromi, Salehi, Madadi Asl & Valizadeh (2023, Front Hum Neurosci 16:1013155, CC BY 4.0,
[doi](https://doi.org/10.3389/fnhum.2022.1013155)), on the shared interfaces (`adapters/`).

| Controller | Does |
| --- | --- |
| `bahadori2023_adbs` | sets the amplitude in proportion to how far beta is above a target, every 50 ms: 5 × (beta − target) / target, held between 0 and 2 mA (Eq. 19 and 20) |
| `bahadori2023_cdbs` | the paper's comparison: always on, at 130 Hz and 2 mA |

Both are our shared [conventional controllers](../baselines/README.md) with this paper's settings. The target is a required argument: the paper
measures it, as the largest beta amplitude of the healthy network. We deliver the result of Eq. 20 as the amplitude itself, in mA; `amplitude="u_times_i"`
multiplies it by the 2 mA of Eq. 21 first.

**State: built, not compared with the paper yet.** We first want [the paper's circuit](../../../plants/parkinsons/bahadori2023/README.md) to
get closer without stimulation. Tests: `plants/parkinsons/bahadori2023/test_bahadori2023.py`.

## Patents

[US 10,596,379](https://patents.google.com/patent/US10596379) (Newronika) describes setting stimulation from the power in a frequency band, in a straight line between a lowest and
a highest value. `bahadori2023_adbs` sets its amplitude in a similar way.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
