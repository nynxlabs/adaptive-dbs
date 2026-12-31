# plants/parkinsons/detorakis2015

> **in progress. a difference here may well be ours, not the paper's.**

A delayed neural field model of the STN-GPe network, from Detorakis, Chaillet, Palfi & Senova
(2015), "Closed-loop stimulation of a delayed neural fields model of parkinsonian STN-GPe network:
a theoretical and computational study", *Front. Neurosci.* 9:237, doi 10.3389/fnins.2015.00237
(CC BY 4.0). Our implementation, written from the paper. The defaults are the paper-only
reading. The authors' code (github gdetor/neuralfieldDBSmodel, BSD-3, commit 178b784) was read as
a reference afterwards, never copied: the `Params` options `grid`, `delay_offset`, `kernel_shift`,
`sigma_form`, `w22_form`, `noise_std_abs`, `alpha_mode` and `init` restate facts found there. They
come from our first pass with the code, which started from our first paper-only pass and keeps its
readings (`sigma_units="normalized"`, `mu2_mm=13.25`, `w22_norm="integral"`), not the defaults below.

**State: being checked.** The paper's five protocols have run: [scores so far](#scores-so-far).

## What it is

Two rate fields on a 1-D line of 15 mm, normalized to [0, 1] with 60 nodes: the STN (first 10
nodes, excitatory) and the GPe (last 10, inhibitory), with the 40 nodes between them standing for
the 10 mm gap. Each node relaxes toward a sigmoid of its delayed synaptic input:

    tau_i dz_i/dt = -z_i + S_i( sum_j int w_ij(r, r') z_j(r', t - |r - r'|/c_j) dr' + I_i(r, t) )

Gaussian STN-GPe kernels, a sparse GPe-GPe kernel, axonal delays of about 5 ms (STN to GPe) and
9 ms (GPe to STN), noisy cortical and striatal inputs, forward Euler at 1 ms. Stimulation is a
rate `u(r, t)` added to the STN input through a light gain `alpha(r)` (optogenetics).

The closed-loop controller from the same paper is
`controllers/parkinsons/detorakis2015/field_proportional.py` (Eq. 2, 5, 6); the paper's five protocols
run from `adapters/detorakis2015_panels.py`.

## Use

```python
from plants.parkinsons.detorakis2015 import STNGPeField, Params
from controllers.parkinsons.detorakis2015.field_proportional import FieldProportional

plant = STNGPeField(Params(), lanes=4, seed=0)     # 4 independent noise realizations
ctrl = FieldProportional(kc=2.0)                   # u = -k_c (z1 - 0)
for k in range(1000):                              # 1 s at dt = 1 ms
    u = ctrl(plant.z1) if k >= 500 else None
    z1, z2 = plant.step(u)
```

Lanes can carry their own `K12`, `K21`, `K22` and `alpha`, so parameter sweeps run vectorized.
This plant takes a continuous rate input, not pulses, so it is not wired to the pulse-based
`adapters/interface.py` yet.

## Many seeds and settings at once (optional JAX backend)

`build(params, lanes, backend="jax")` gives `STNGPeFieldJax` (`jaxfield.py`, `uv sync --group gpu`): the same
model on a CPU or GPU, with one `Params` per lane if you like (delays and kernels included), and a
compiled time loop. NumPy stays the default and the reference.

**It matches our own NumPy version** in float64 and float32: 24 of 24 measures over 64 noise runs, and within
1e-11 spk/s at every step when both get the same noise in float64. That compares two versions of ours with each other,
not with the paper. The rules, results and speeds are in [PARITY.md](PARITY.md).

```python
from plants.parkinsons.detorakis2015 import Params, build
from plants.parkinsons.detorakis2015.parity.common import proportional   # Eq. 2, 5, 6 as a JAX hook

settings = [Params(K12=k) for k in (20.0, 30.0, 40.0)]
plant = build(settings, seed=[0, 0, 0], backend="jax")     # one seed per lane; equal seeds share their noise
law, state = proportional(2.0, lanes=3, on_step=500)
out = plant.run(1000, control=law, control_state=state)    # out["z1"]: spatial means, (1000, 3)
```

`rng="jax"` draws the noise on the device, which suits big batches: the same distribution as the
reference's, but other numbers.

## Gaps we filled

The paper leaves the grid, the delay discretization, the noise, the initial history and the length
scale of the kernel widths open, and its printed kernel arguments need a reading (we use
topographic bands on the block diagonal). We read the kernel widths on each population's own
[0, 1] (2.5 mm): that is the scale on which the printed Gaussian reproduces the paper's printed
GPe-GPe norm (0.954 against 0.95). The other readings we tried are still there, each behind a
`Params` switch.

## Scores so far

We wrote 31 checks from numbers and statements printed in the paper's text and tables, before any scored
run. None uses a value read off a plot. The tolerances are ours. Every build below gets the same score on
seeds 0 and 1.

| Build | A, nominal | A, sweep | B | C | D | E | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **going off the paper** (the defaults here) | 8/10 | 1/3 | 2/2 | 8/8 | 2/2 | 4/6 | **25/31** |
| gaps filled with facts from the authors' code | 10/10 | 1/3 | 2/2 | 7/8 | 2/2 | 4/6 | **26/31** |
| every setting we took from the authors' code | 10/10 | 2/3 | 1/2 | 7/8 | 2/2 | 5/6 | **27/31** |

A: the rhythm without stimulation, at the printed values and over 100,000 combinations within 35% of them.
B: light at each point in space. C: part of the STN doesn't respond to light. D: one light source for all.
E: a delay T between reading and stimulating.

**Going off the paper, this is how far we got.** The six checks we miss:

| What we looked for | The paper | Ours, seeds 0 and 1 |
| --- | --- | --- |
| rhythm at the printed values, STN and GPe (2 checks) | about 19 Hz; we accept 17 to 21 | 16.9 and 17.0 Hz, 16.8 and 16.8 Hz |
| sweep runs that oscillate outside 13 to 25 Hz, STN and GPe (2 checks) | none | 1,346 and 1,347, 1,167 and 1,175 of 100,000 |
| T = 10 ms at k_c = 2: beta left, as a share of no stimulation | no longer disrupted; we count that as over 0.5 | 0.11 and 0.11 |
| shortest T we tried at k_c = 2 that no longer disrupts beta | 10 ms | 13 and 13 ms |

- **More seeds.** Going off the paper, seeds 1000 to 1199 give the same result on all 28 checks outside the
  sweep, 24 passed, on every one of the 200. We haven't repeated the sweep on them. With the gaps filled, seed 4
  gets 25/31 instead of 26: the check that axons ten times faster stop the rhythm sits close to our limit, and
  is missed on 2 of the 20 seeds we tried (0 to 19).
- **The rhythm depends on how a delay becomes time steps**, which we didn't find in the paper. In our build,
  rounding delays down instead of to the nearest step gives 17.5 Hz (27/31, seed 0), and letting every delay
  act one step shorter gives 18.6 Hz (26/31, seeds 0 and 1). We keep ordinary rounding: we don't pick
  a reading by its score.
- **With the code's facts** the rhythm is at 19 Hz in both builds. They miss another check instead: with half
  the STN not responding, at k_c = 2, the paper says about 30 spk/s is left, and we get 4.5 and 5.3 with the
  gaps filled, 2.2 with every setting.
- **The three totals don't measure quite the same thing.** The checks are the same, but both code builds also
  measure amplitude and frequency the code's way, and the last one uses the code's own run settings for each
  protocol, so its sweep is smaller than in our other two builds.
- **These two builds aren't in this repository yet.** One AI agent read the authors' code and wrote down facts,
  and another, who never saw it, built from those. The `Params` options above are from the earlier pass. We leave
  its scores out, because it has a slip of ours: with `grid="linspace"`, the default light gain still uses the
  positions of the other grid.
