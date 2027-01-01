# controllers/parkinsons/baselines

Conventional DBS controllers on the shared interfaces (`adapters/`). Each one declares the
signal and stimulation parameters it needs, so the adapter only pairs it with plants that have
them.

| Controller | Does | Source (cited by name; no values taken yet) | licenses.yaml |
| --- | --- | --- | --- |
| `NoStim` | stimulation off; the reference for suppression | general practice | `core` |
| `ContinuousDBS` | on all the time at a set frequency (optional amplitude, pulse width) | conventional open-loop DBS, e.g. Bronte-Stewart et al. 2020 | `core`, `paper.bronte-stewart2020` |
| `SingleThreshold` | on above a threshold, off below | Bronte-Stewart et al. 2020 | `core`, `paper.bronte-stewart2020` |
| `DualThreshold` | hold band: ramp amplitude up above it, down below it, hold inside (or on/off with hysteresis) | Bronte-Stewart et al. 2020 (in place of Velisar 2019, which is subscription-only) | `core`, `paper.bronte-stewart2020` |
| `ProportionalController`, `PIController` | P / PI on amplitude, frequency or pulse width, with output clamps, a rate limit and conditional-integration anti-windup | Su et al. 2019, Zhu et al. 2021; control law from textbook control theory | `core`, `paper.su2019`, `paper.zhu2021` |

We cite only CC BY papers and general control theory here. A controller that follows one paper has its
own folder next to this one, named after the paper. The two threshold rules with settings from studies in
people are [Little et al. 2013](../little2013/README.md) and [Bronte-Stewart et al. 2020](../brontestewart2020/README.md).

## Parameters

- **Calibration:** `calibrate(plant, biomarker, seed=..., duration_s=...)` runs `NoStim` on the
  same plant and seed and returns one biomarker value per control period (the mean of that
  period's samples). Each threshold or setpoint baseline has a `.calibrated(cal, ...)`
  constructor that takes its level as a percentile of those values.
- **Defaults are testbed conventions, not paper values:** control period 10 ms; single
  threshold at the 50th percentile; dual-threshold band at the 25th and 75th; PI setpoint at the
  25th. Gains, limits, ramp rates and the continuous-DBS frequency have no defaults.
- **Paper presets come later,** from each paper's pawtrace spec. We don't fill them in from
  memory.

## Patents

- **`ProportionalController`:** [US 10,596,379](https://patents.google.com/patent/US10596379) (Newronika) describes setting stimulation from the power in a frequency band, in a straight
  line between a lowest and a highest value.
- **`DualThreshold`:** [US 10,864,368](https://patents.google.com/patent/US10864368) (Medtronic) describes keeping beta between two bounds that are set in a certain way. Ours takes any two
  numbers.
- **`SingleThreshold`:** the application [US 2025/0194986](https://patents.google.com/patent/US20250194986A1) (Newronika) describes acting when
  beta reaches a threshold measured off medication. Ours takes any number.
- **Any of them that sets more than two strengths:** the application [US 2023/0191130](https://patents.google.com/patent/US20230191130A1) (Purdue University) describes, in broad terms, watching for
  abnormal activity and answering with stimulation of more than two levels.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
