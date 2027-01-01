# plants/parkinsons/vanalbada2009

> **in progress. a difference here may well be ours, not the paper's.**

The van Albada & Robinson (2009) mean-field model of the basal ganglia-thalamocortical system,
rebuilt from the papers (Paper I: equations, parameters, fixed points; Paper II: dynamics and
spectra). We read the authors' arXiv postings (1801.01822, 1801.01821), not the journal copies.
Every value in `params.py` carries the spec or ledger id it comes from (`a:` Paper I, `b:`
Paper II, `ledger:` a gap we filled).

**Status: being checked.** Going off the two papers alone, 42 of 67 checks pass so far, and 45 of 67 with one
definition taken from the authors' earlier papers ([scores](#how-far-we-got)).

- **Nine populations:** cortex excitatory (`e`) and inhibitory (`i`), striatal D1 (`d1`) and D2
  (`d2`), GPi (`p1`), GPe (`p2`), STN (`z`), thalamic relay (`s`) and reticular nucleus (`r`),
  driven by brainstem input to the relay nucleus.
- **States:** `healthy()` and `full_parkinsonian()` (Paper I § 3.4). `fixed_point()` solves the
  steady state by the paper's chain of equations; `loop_gains()` gives Paper II's gains.
- **Simulation:** `BGTCS(params, n=lanes, dt=1e-3)` steps `n` independent copies at once.
  `step(stim_dv)` adds a stimulus to the STN mean potential; `lfp()` reads the GPi potential.
- **Printed states:** `states.py` has Paper I Table 3's 15 parameter sets, Paper II's four limit cycles
  and its GPe lesion.
- **Linear analysis:** `linear.py` solves Paper II's linearized equations for the uniform mode: the
  response to brainstem input, dispersion roots, a count of unstable roots, and the value of any one
  gain at which a state turns unstable. The tests hold it to the simulation and to a solution by hand.
- **Checks:** `panels.py` measures what the papers print: rates, gains, instability thresholds, linear
  and simulated spectra, limit cycles, answers to a cortical pulse. The printed numbers come in through
  each entry's `config`; `test_panels.py` shows the keys.

## Try it

From the repository's main folder, this prints two steady firing rates, healthy and with
Parkinson's. Start `uv run python`, then paste it in, or save it as a file there:

```python
from plants.parkinsons.vanalbada2009.fixed_point import fixed_point
from plants.parkinsons.vanalbada2009.params import full_parkinsonian, healthy

for name, state in (("healthy", healthy()), ("Parkinson's", full_parkinsonian())):
    rates = fixed_point(state)
    print(f"{name}: STN {rates['z']:.1f}, GPi {rates['p1']:.1f} spikes/s")
```

```text
healthy: STN 28.2, GPi 68.5 spikes/s
Parkinson's: STN 36.0, GPi 111.6 spikes/s
```

## Many settings and seeds at once (optional JAX backend)

`build(params, n, backend="jax")` gives `BGTCSJax` (`jaxfield.py`, `uv sync --group gpu`): the same model on a
CPU or GPU, with one `Params` and one noise seed per lane if you like, and a compiled time loop. NumPy
stays the default and the reference.

**It matches our own NumPy version** in float64 and float32: 31 of 31 measures over 256 noise runs, and within
1e-12 mV at every step when both get the same noise in float64. That compares two versions of ours with each other,
not with the papers, and none of the scores below come from it. The rules, results and speeds are in
[PARITY.md](PARITY.md).

```python
from plants.parkinsons.vanalbada2009 import build, full_parkinsonian

plant = build(full_parkinsonian(), 64, backend="jax", seeds=range(64))   # platform="cpu" | "gpu", dtype="float64" | "float32"
v_gpi = plant.run(20_000, record_every=5)["p1"]                          # (4000, 64), mV
```

A closed loop goes in as `control(state, V, k)`, a JAX function. `adapters/grado2018_jax.py` does this for the
phase-triggered stimulation of Grado et al. (2018). Their sweep and optimizer trials still run on NumPy.

## Where we filled gaps

- **Missing Table 2 values.** Paper I's arXiv copy prints Table 2 cut off after the firing
  thresholds. We worked σ' and the 13 missing connection strengths back out of the paper's own
  printed numbers (Table 3's fixed-point rates and the printed loop gains); with them the plant
  reproduces all 120 Table 3 rates to two significant figures and every printed gain. A
  maintainer has checked them against the journal's Table 2 by hand, and all match.
- **Local delays** (within cortex, striatum and GPe, and brainstem to relay) are zero, as the
  papers model only the long-range ones.
- **Integrator.** The papers don't name one. We integrate each dendritic filter exactly over a
  step (zero-order hold); this matches 10 µs Euler to within 3%, where plain Euler at 1 ms
  distorts states near an instability.
- **Linear spectrum and thresholds.** We solve the full set of linearized equations as a matrix.
- **Spectra.** We didn't find how relative power is normalized, the time step of the noise, or a window
  for the epochs. We use power from 1 Hz up as the total, a new noise value every 1 ms, and no window.
- **How close is close enough.** Also ours: printed rates and gains must round to the printed value,
  thresholds and frequencies may be one unit of the last printed digit off, and simulated shares must lie
  within the spread of single 60-epoch runs.

## How far we got

We wrote the checks down before running them, then ran each once. The simulated spectra use one seed
(910) with 32 repeats of the paper's 60 epochs; nothing else is random. No printed number we compare with
was read off a plot.

| Checks | The two papers alone | With the 2007 definition |
| --- | --- | --- |
| Paper I: Table 3's rates, the three fixed points, rates against the drive | 5 of 6 | same |
| Paper II: loop gains and the GPe lesion | 6 of 6 | same |
| Paper II: instability thresholds (Table 2) | 2 of 6 | same |
| Paper II: linear cortical spectrum | 6 of 14 | 8 of 14 |
| Paper II: four limit cycles | 10 of 11 | same |
| Paper II: simulated spectra under noise | 13 of 24 | 14 of 24 |
| **All** | **42 of 67** | **45 of 67** |

- **We already knew or expected the answer to 15 of the 67**, from our tests and earlier runs; 12 of those
  pass going off the papers alone, and 30 of the 52 new ones do. Table 3's rates and two of Table 2's
  thresholds also went into working out the missing strengths, so matching them says little about the circuit.
- **The 2007 definition** is our second step, similar work. Two earlier papers by the same first and last
  authors (arXiv [1801.01748](https://arxiv.org/abs/1801.01748) and
  [1801.01711](https://arxiv.org/abs/1801.01711)) define relative power as a band's power over the total
  from 0.2 to 49.6 Hz. They say it for EEG recordings, not for this model. Only the two rows on spectra
  depend on it, and the simulated ones ran on a new seed (920). We knew roughly how it would come out
  before running it, so three more checks aren't evidence that it's the right reading.
- **Not scored:** the GPe's answer to a cortical pulse, 3 of 7. We didn't find which variable the pulse is
  added to, so we guessed.

**Settings of the scored runs.** Limit cycles: 0.1 ms steps, no noise, a 1 mV kick to the relay cells, 20 s
dropped, 20 s measured. Simulated spectra: 1 ms steps, noise of 2 spikes/s SD on the drive, 10 s dropped, then
60 epochs of 2 s. Rates against the drive: 5, 10, 20 and 30 spikes/s. GPe lesion: its connections at 0.1 of their
strength.

**Where we're off so far, still looking for why:**

- **Thresholds.** 15 of the 20 upper and 13 of the 17 lower ones are within one unit of the last printed digit,
  the cortical gains apart. Each check needs all of its rows.
- **Rates against the drive.** Our GPe rate falls from 47.6 to 43.7 spikes/s as the brainstem drive goes from
  10 to 30; the other rates rise. We look for all of them rising. Paper I also describes the GPe rate first falling as the
  cortical and thalamic input grows, so our check may be too simple.
- **A limit cycle.** The second, weaker rhythm of case d is at 3.2 Hz in ours and 3.6 Hz in the paper.
  It depends on the time step: 3.56 Hz at 0.2 ms, 3.22 at 0.1 ms (the one we score) and 3.12 at 0.05 ms.
- **Total cortical power** in the full parkinsonian state is 86.5% of healthy in our linear spectrum, 89% in the paper.
- **Band shares.** The share of 15-25 Hz power in the simulated rates, in percent, healthy → full parkinsonian:

| Population | Paper II | Ours, total from 1 Hz | Ours, 2007 definition |
| --- | --- | --- | --- |
| cortex | 4.0 → 5.2 | 6.4 → 6.3 | 4.3 → 5.4 |
| striatum D1 | 25 → 27 | 19.0 → 26.1 | 12.3 → 21.9 |
| STN | 5 → 12 | 5.6 → 8.1 | 3.7 → 6.8 |
| GPe | goes down | 8.5 → 21.2 | 7.5 → 18.3 |
| GPe, share of power from 7 Hz | 36 → 38 | 13.5 → 49.7 | 13.6 → 49.9 |
| GPi | goes down | 4.4 → 5.9 | 3.4 → 4.9 |

**Before you use the GPi signal:** its spectrum is the part we're least sure of, and it's what `lfp()` reads.
In the full parkinsonian state it peaks near 18 Hz in our rebuild. Grado et al. (2018) give 29 Hz for the
dopamine-depleted state they use; going off the papers, we couldn't find which parameters make it, so it may be a different state
([their controller's page](../../../controllers/parkinsons/grado2018/README.md#how-far-we-got)).
