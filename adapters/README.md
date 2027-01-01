# adapters

The shared interfaces between plants (simulated circuits) and controllers, and the adapter that
pairs one controller with one plant. Plain Python: dataclasses and `typing.Protocol`, no
framework.

A controller runs on a plant only where its signals and stimulation line up with that plant.
Each side declares what it has or needs, and the adapter refuses a pair that doesn't fit.

New here? [docs/compare.md](../docs/compare.md) starts from three short examples: your controller,
your plant, or only your numbers.

## Pieces

| Module | Holds |
| --- | --- |
| `interface.py` | `StimCommand` (frequency_hz, amplitude, pulse_width_ms, on, and phase_rad for sinusoidal stimulation; `None` = keep), `StimState` (`SinusoidState` for sinusoidal stimulation), `StimLimits`, `Pulses`, `SignalSpec`, `Observation`, `StepResult`, `PlantCapabilities`, `ControllerNeeds`, `SignalNeed`, and the `Plant`, `Controller` and `ActionMap` protocols |
| `pairing.py` | `check_pair` (lists every mismatch), `Adapter` (refuses mismatched pairs, then runs them), `Trace` |
| `pulses.py` | `PulseClock`: pulse times from a stimulation state, phase kept across steps |
| `metrics.py` | the shared metrics: biomarker mean and suppression against no stimulation, time-on fraction, mean frequency / amplitude while on, pulse rate, energy (Σ I²·PW per second over delivered pulses) |
| `results.py` | result files with units, seeds, settings and code version, and the command that compares two of them ([docs/compare.md](../docs/compare.md)) |
| `beta_arv.py` | the beta ARV readout from an LFP stream (Chebyshev band-pass centred on the spectral peak, rectified, averaged over an epoch), every detail a keyword; needs the `signal` extra (scipy) |
| `beta_p2p.py` | the beta peak-to-peak readout of Join et al. 2025, streaming: causal windowed-sinc FIR band-pass (13-30 Hz), gain compensation, max - min over a sliding 1/13 s window; numpy only |
| `synchrony.py` | the measures of Shi, Du & Wang 2021: voltage and spike synchrony, the share of power at 2-10 Hz, and the peak there; for plants that record single cells |
| `clinical_lfp.py` | the beta reading of Little et al. 2013 from an LFP stream (`BetaStream`: band-pass, rectified, moving average), and wrappers that run a controller on an LFP (`OnLfp`) or on a plant that only takes an amplitude (`AmplitudeOnly`); needs the `signal` extra (scipy) |
| `beta_bursts.py` | beta bursts as Tinkhauser et al. 2017 count them: one percentile threshold for all conditions, bursts of 100 ms or more, nine duration windows |
| `scenarios/clinical_rules.py` | our own comparison of rules tested in people with constant stimulation of the same power, on any plant with an LFP and an amplitude ([scores](../extras/fleming2020/twin/studies/clinical-rules.md)) |
| `scenarios/clinical_bursts.py` | the same rules while beta comes in bursts: each against a constant of exactly its own power, and against its own amplitudes played blind |
| `scenarios/clinical_slow.py` | the same rules and rivals while the drive stays high or low for 30 s at a time, with starts spread over the cycle so a blind replay is really blind |
| `scenarios/varying_beta.py` | our own study of controllers with fixed settings while the beta level changes ([scores](../extras/fleming2020/twin/studies/varying-beta.md)) |
| `phase_locking.py` | how closely each cell's spikes, and a whole population's, follow a rhythm, with spectra, band power and bursts (Koelman & Lowery 2019); for any circuit that records single cells ([example](../plants/parkinsons/koelman2019/README.md#the-phase-locking-measure)); needs the `signal` extra (scipy) |
| `join2026_panels.py` | the pawtrace panel entries for Join et al. 2025: the three scenarios (open and closed loop, iP controller, Holgado plant) and the iP / sampled-PI checks |
| `grado2018_jax.py`, `grado2018_parity.py` | the phase-triggered loop of Grado et al. 2018 on the van Albada plant's optional JAX backend, and the runs that check both against our NumPy versions |
| `phase_response.py` | `PhaseResponse`: a neuron's phase response curve as a Fourier series, which a plant hands to a phase-based controller |
| `zimet2025_panels.py` | the pawtrace panel entries for Zimet et al. 2025: neuron pairs, large beta, and the population under event-based stimulation |
| `moehlis2026_panels.py` | the pawtrace panel entries for Moehlis et al. 2026: neuron pairs with and without charge balance, and even and uneven populations under event-triggered stimulation |
| `wilson2015_panels.py` | the pawtrace panel entries for Wilson & Moehlis 2015: the two neurons' rates, the number of clusters, the sign of the Lyapunov exponent, and the share of noisy neurons in each cluster |
| `west2022_panels.py` | the pawtrace panel entries for West et al. 2022: the search for the two values we didn't find, the on-line phase estimate, and three sets that haven't been run yet (network states, stimulation at 12 phases, recovery of other states) |
| `mirkhani2025_panels.py` | the pawtrace panel entries for Mirkhani et al. 2025: phase-locked blocks on each rat's fit and over a sweep of the coupling, and the fitted networks without pulses |
| `dovzhenok2012_panels.py` | the pawtrace panel entries for Dovzhenok & Rubchinsky 2012: the three cells in the normal and parkinsonian states and with two connections cut, and tremor against dopamine; the sweeps over currents, calcium speed, delays and the relay neuron haven't been run yet |
| `dovzhenok2013_panels.py` | the pawtrace panel entries for Dovzhenok et al. 2013: how much of the STN each electrode arrangement stimulates, and three sets with delayed feedback, which need a full parameter set and haven't been run. Also `n_components`, the paper's measure of synchrony |
| `tse2026_panels.py` | the pawtrace panel entries for Tse, Ermentrout & Rubin 2026: the rate model with and without the STN over drive, strength and delay, and single cells locked to periodic inhibition. The paper's spiking network isn't included |
| `ortone2023_panels.py` | the pawtrace panel entries for Ortone et al. 2023: firing rates of the full network, the helper populations of its two-loop version, and the beta protocols, which haven't been run yet |
| `olumuyiwa2025_panels.py` | the pawtrace panel entries for Olumuyiwa & Kumar 2025: the network without pulses, with learning off and on; the runs with pulses and with its controller haven't been run yet |
| `pavlides2015_panels.py`, `pavlides2015_fit.py` | the pawtrace panel entries for Pavlides et al. 2015: each model intact and with its connections blocked, the linear models' stability, frequency against delay, and the paper's fit run again |
| `ahmadipour2026_panels.py` | the pawtrace panel entries for Ahmadipour et al. 2026: healthy and parkinsonian networks, sweeps over the share of stimulated axons, and single plastic synapses; the frequency map and the variants haven't been run yet |
| `popovych2019_panels.py` | the pawtrace panel entries for Popovych & Tass 2019: conditions over several networks and ramp times in a resumable process pool, sweeps over K, LFP burst lengths, and the choice of wave-free networks. Only the unstimulated network has been run |
| `popovych2017_panels.py` | the pawtrace panel entries for Popovych, Lysyansky & Tass 2017: runs whose K ramps or steps up, read over one window per K, and power-law fits. Only the unstimulated networks have been run |
| `popovych2017pulsatile_panels.py` | the pawtrace panel entries for Popovych et al. 2017 (PLOS ONE): conditions, sweeps over K and sweeps over the delay. Only the unstimulated network has been run |
| `popovych2018_panels.py` | the pawtrace panel entries for Popovych & Tass 2018: the unstimulated network at three couplings, and smooth stimulation at four sites. Not run yet |
| `rosenblum2020_panels.py` | the pawtrace panel entries for Rosenblum 2020: both ensembles alone and under its controller with fixed and self-tuned settings, nine pulse shapes, a mistuned phase estimate, and strong coupling |
| `wave_free.py` | starting networks without a travelling wave for the other papers on the Popovych 2019 circuit: that paper's rule and search at another coupling |
| `run_pool.py` | long simulation runs in a process pool, each saved as it finishes under its settings and code, so an interrupted panel resumes |
| `kromer2023_panels.py` | the pawtrace panel entries for Kromer, Bokil & Tass 2023: firing rates, responses to cortical pulses with and without one input cut, and three sets that haven't been run yet (spread of rates, responses along the line, two pulses) |
| `fourier_prc.py` | `FourierPRC`: a phase response curve as a Fourier series with its derivatives, which the Moehlis et al. 2025 plant computes and its controller reads |
| `moehlis2025_panels.py` | the pawtrace panel entries for Moehlis et al. 2025: phase pairs, and the population under event-triggered stimulation |
| `amplitude_fields.py` | amplitude fields of a noisy oscillator around a stable focus in the plane (Duchet et al. 2021): isostable and Hilbert amplitude, what a pulse changes at each point, and the same along the coming cycle |
| `duchet2021_panels.py` | builds the phase-space controller of Duchet et al. 2021 from a set of model parameters, checks our discount factor against the text, and holds the pawtrace panel entries |
| `duchet2021_experiment.py`, `duchet2021_fast.py` | that paper's comparisons of isostable, Hilbert and phase-locked stimulation on three patient fits, and the compiled loop they run on |
| `weerasinghe2019_panels.py` | the pawtrace panel entries for Weerasinghe et al. 2019: simulated against reduced response curves, how the amplitude and phase curves go together, pulses that reach only some oscillators, and power at negative frequencies |
| `tian2024_panels.py` | the pawtrace panel entry for Tian et al. 2024: their frequency controller on a table of their model's outputs |
| `chen2026_panels.py` | the pawtrace panel entries for Chen et al. 2026: constant and stepped beta targets. They refuse to run on the real circuit until its open settings are settled |
| `su2019_panels.py` | the pawtrace panel entries for Su et al. 2019 and Zhu et al. 2021: constant and moving beta targets, the linear model behind Su's gains, and the error of Zhu's controllers. They refuse to run until a config names the circuit |
| `sermon2024_panels.py` | the pawtrace panel entries for Sermon et al. 2024: how the evoked activity's frequency falls during stimulation, across stimulation rates, strengths, sessions and bursts, and two-cell and altered-model checks |
| `bahadori2023_panels.py` | the pawtrace panel entries for Bahadori-Jahromi et al. 2023: the unstimulated network, its proportional controller against constant stimulation, and the search for the values we didn't find in the paper |
| `dastin2025.py`, `dastin2025_panels.py` | the test surfaces of Dastin-van Rijn & Widge 2025 (random responses to amplitude and pulse width, with a safety limit and a chosen effect size), and the pawtrace panel entries: the search on 240 of them, and the model's variance at the edges |
| `cole2024.py` | the subject model of Cole et al. 2024 (a memory score against amplitude, fitted to data you give it) and its scores for a search: final error, overshoot, samples to converge. We don't have the paper's data, so nothing has been run |
| `leblois2006_panels.py` | the pawtrace panel entries for Leblois et al. 2006: the reduced model's four regimes, and the full network at rest; the sweep over dopamine and the movement input haven't been run yet |
| `lindahl2016_panels.py` | the pawtrace panel entries for Lindahl & Hellgren Kotaleski 2016: single cells, the network with and without dopamine, striatal rates by source of inhibition, and choosing between two actions. Undoing, scaling or silencing one part hasn't been run yet |
| `so2012_panels.py` | the pawtrace panel entries for So, Kent & Grill 2012: single cells, and the network healthy, parkinsonian and with 130 Hz stimulation. Other frequencies, the monkeys' and contacts' shares, and local cells against passing fibers haven't been run yet |
| `shi2021_panels.py` | the pawtrace panel entries for Shi, Du & Wang 2021: whether the GPe falls silent under strong striatal input. Synchrony and slow rhythms against the striatal and the cortical input haven't been run yet |
| `krylov2019.py`, `krylov2019_jax.py` | trains the pulse controller of Krylov et al. 2019 on its populations of oscillators and plays the paper's protocol; the same training in JAX, for many at once. No training has been run yet |
| `krylov2019_panels.py` | the pawtrace panel entries for Krylov et al. 2019: both populations without stimulation, and the trained controller, which hasn't been run yet |
| `mixed_model.py` | F-tests for a linear model with one random intercept (Satterthwaite's degrees of freedom) |
| `datasets/pesd.py` | the PESD dataset (CC0, linked, cloned by you): loader and the check of our readout against its own ARV |
| `scenarios/biswas2024.py` | the 30 s controller comparison of Biswas & An 2024 (off, open loop 2.5 mA, on-off and dual LIF) on any amplitude plant, through `run_scenario`; MSE, power and suppression efficiency in every reading the paper leaves open |
| `scenarios/siddique2026.py` | the 30 s controller comparison of Siddique et al. 2026 (off, open loop 2.5 mA, Fleming et al.'s on-off and dual-threshold, SiLIF and nine variants of it): power, efficiency, beta, and the neuron's firing rate alone |
| `scenarios/chen2026.py` | the circuit settings (disease variable `pd`, 13-35 Hz GPi beta power), targets and scores of Chen et al. 2026, on the Kumaravelu 2016 plant |
| `scenarios/su2019.py` | the step and sine targets, model-fitting input and scores of Su et al. 2019, and the last-4-s error of Zhu et al. 2021 |
| `scenarios/fleming2023.py` | the two scores of Fleming, Senneff & Lowery 2023: mean error above the target relative to DBS off (Eq. 13), and mean power relative to constant DBS at 2.5 mA, 60 µs and 130 Hz (Eq. 14) |
| `scenarios/fleming2020_selftuning.py` | the three 130 s scenarios of Fleming et al. 2020 (target, beta and impedance changes) as data, `run_scenario` (per-step log written to disk as it runs, finished runs reused), Eq. (10) MSE and Eq. (11) power under both readings, and the Table 2 panel series |

## What each side declares

A **plant** (`PlantClass(config, seed)`, `reset(seed=None)`, `step(duration_s, command)`)
declares `PlantCapabilities`:

- `stim`: the stimulation parameters it accepts, with ranges (frequency, amplitude and its
  units, pulse width, on/off, and the phase of sinusoidal stimulation);
- `signals`: what it records, each with a name, units and sampling rate;
- `min_step_s`: its shortest step (every step is a whole number of them);
- `initial_stim`: the stimulation after a reset.

A **controller** (`reset(seed)`, `act(observation)`) declares `ControllerNeeds`: the signals it
reads (name, units, optional minimum rate), the stimulation parameters its commands set (and
optionally their ranges and amplitude units), its control period, and whether it emits
`StimCommand`s or actions in its own space.

## What the adapter checks

Before running, `Adapter(controller, plant, signal_map=..., action_map=...)` refuses the pair
with `IncompatiblePairError`, listing every mismatch, if:

- the plant records no signal of that name (after `signal_map` renames), or in other units,
  or sampled too slowly (default: at least one sample per control period);
- a command would set a parameter the plant doesn't accept, or could leave its range;
- the control period isn't a whole number of plant steps;
- an action-emitting controller has no action map, or the map doesn't set what it needs.

While running, it rejects any command that sets an undeclared parameter or an out-of-range
value (`StimCommandError`). The controller's observation for each period is the plant's
signals from the period before, renamed to the controller's names.

Seeds: `run(duration_s, seed)` resets the plant with `seed` and the controller with a seed
derived from it, so the two never share a random stream.
