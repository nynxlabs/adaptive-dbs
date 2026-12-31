# plants/parkinsons/vanalbada2009

The van Albada & Robinson (2009) mean-field model of the basal ganglia-thalamocortical system,
rebuilt from the papers (Paper I: equations, parameters, fixed points; Paper II: dynamics and
spectra). We read the authors' arXiv postings (1801.01822, 1801.01821), not the journal copies.
Every value in `params.py` carries the spec or ledger id it comes from (`a:` Paper I, `b:`
Paper II, `ledger:` a gap we filled).

- **Nine populations:** cortex excitatory (`e`) and inhibitory (`i`), striatal D1 (`d1`) and D2
  (`d2`), GPi (`p1`), GPe (`p2`), STN (`z`), thalamic relay (`s`) and reticular nucleus (`r`),
  driven by brainstem input to the relay nucleus.
- **States:** `healthy()` and `full_parkinsonian()` (Paper I § 3.4). `fixed_point()` solves the
  steady state by the paper's chain of equations; `loop_gains()` gives Paper II's gains.
- **Simulation:** `BGTCS(params, n=lanes, dt=1e-3)` steps `n` independent copies at once.
  `step(stim_dv)` adds a stimulus to the STN mean potential; `lfp()` reads the GPi potential.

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

## Where we filled gaps

- **Missing Table 2 values.** Paper I's arXiv copy prints Table 2 cut off after the firing
  thresholds. We worked σ' and the 13 missing connection strengths back out of the paper's own
  printed numbers (Table 3's fixed-point rates and the printed loop gains); with them the plant
  reproduces all 120 Table 3 rates to two significant figures and every printed gain. These are
  waiting on a check against the journal's Table 2 by hand.
- **Local delays** (within cortex, striatum and GPe, and brainstem to relay) are zero, as the
  papers model only the long-range ones.
- **Integrator.** The papers don't name one. We integrate each dendritic filter exactly over a
  step (zero-order hold); this matches 10 µs Euler to within 3%, where plain Euler at 1 ms
  distorts states near an instability.

## How it compares with Paper II

The fixed points and gains match. Spectral results are not published yet.
