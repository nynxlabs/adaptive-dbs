# plants/parkinsons/moehlis2025

**In progress. A difference here may well be ours, not the paper's.**

**Where it stands: built, not compared.** The neurons, the pairs, the population and the stimuli are written, and their
tests pass. The tests check our code against the paper's equations and small made-up examples. We haven't run the paper's
experiments yet, so there are no scores to show.

The neurons of Moehlis, Zimet & Rajabi (2025), "Nearly Optimal Chaotic Desynchronization of Neural
Oscillators" (IEEE CDC 2025). The paper looks for a formula that comes close to the cheapest stimulus for driving
synchronized neurons apart. We wrote this from the arXiv copy, [2509.19531](https://arxiv.org/abs/2509.19531)
(CC BY 4.0), only, and haven't looked for its authors' code. These are generic oscillating neurons: Parkinson's
disease is the paper's motivation, and nothing in the model is fitted to it.

| File | Holds |
| --- | --- |
| `params.py` | the neuron's and the population's constants, with their place in the paper |
| `neuron.py` | the reduced Hodgkin-Huxley neuron (V, n), its limit cycle, and its phase response curve from the adjoint equation |
| `pair.py` | two phase oscillators under one stimulus, and the sine and SNIPER response curves |
| `population.py` | 100 coupled, noisy neurons, as `CoupledNeurons` behind the shared `Plant` interface |

The stimulus is a continuous waveform rather than a pulse train: a controller sets `amplitude`, signed, in
uA/cm², every time step, and reads `mean_voltage`. `Pulses` is always empty, so the shared pulse-energy
metric doesn't apply; the paper's energy is the integral of the squared amplitude. The controller is
[controllers/parkinsons/moehlis2025](../../../controllers/parkinsons/moehlis2025/README.md), and
`adapters/moehlis2025_panels.py` runs both.

The group's other 2025 paper, on a stimulus with a size limit, is in [zimet2025](../zimet2025/README.md). We built the two
separately, so they share no code.

## What we couldn't find in the paper, and what we chose

| Open | We use | Also available |
| --- | --- | --- |
| beta for the population's stimulus | 7, the paper's value for a pair of these neurons | any `beta`; it has no default in the code |
| how the noise scales with the time step | white noise of intensity 2D: `sqrt(2 D dt) N(0,1)` per step | `noise: per_step` |
| integrator and step | Euler-Maruyama, 0.01 ms | `dt_ms` |
| starting state | every neuron at the spike, control live from the start | `start_phase` |
| what phase 0 is | the voltage peak | upward crossing of a voltage (`phase_zero`); this moves the stimulus's origin, not where the neurons start |
| a measure of spikes and synchrony | upward crossing of 0 mV; phase order parameter from spike times | |
| the values of beta in the sweep | 1 to 10 in whole steps | |

The population's energies depend on beta, so a difference there could come from our choice of 7.

## What's next

Run the pairs and the population. We wrote down what counts as a match ahead of those runs; the criteria are kept
separately for now, and we'll publish them with the numbers, whether they match or not.

## Tests

```bash
uv run pytest -q plants/parkinsons/moehlis2025 tests/test_moehlis2025_controller.py tests/test_moehlis2025_panels.py
```
