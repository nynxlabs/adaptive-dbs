# plants/parkinsons/holgado2010

**In progress. A difference here may well be ours, not the paper's.**

The delayed STN-GPe firing-rate model of Nevado-Holgado, Terry & Bogacz (2010): two delay
differential equations, one for the subthalamic nucleus (x1) and one for the external globus
pallidus (x2), coupled through sigmoid activation functions. We take its equations and values
from Join, Orłowski, Chaillet, Lowery, Mounier & Fliess (2025, CC BY 4.0, HAL hal-05551494),
Eq. 8 and §3, and every value in `params.py` cites its item in that paper's pawtrace spec
(`join2026`). The same model class, with the same values, is the firing-rate model of Fleming,
Orłowski, Lowery & Chaillet (2020).

```
tau1 x1' = -x1 + S1( c11 x1(t - d11) - c12 x2(t - d12) + g1 (p + u1) )
tau2 x2' = -x2 + S2( c21 x1(t - d21) - c22 x2(t - d22) + s g2 u2 )
S(x) = M B / (B + exp(-4x/M) (M - B))
```

| Parameter | Value |
| --- | --- |
| coupling c11, c12, c21, c22 | 0, 3, 10, 0.9 |
| input gains g1, g2 (Join's b1, b2) | 5, 139.4 |
| time constants tau1, tau2 | 6, 14 ms |
| delays d11 = d22, d12 = d21 | 4, 6 ms |
| sigmoids M1, B1, M2, B2 (Join's m1, b1, m2, b2) | 300, 17, 400, 75 |

Choices the paper leaves open, each a ledger entry in our pawtrace project:

- **Striatal sign `u2_sign`.** Join's Eq. 8b prints `+ b2 u2`; Fleming et al. (2020) print the
  same model with `- b2 u2`. Both are selectable. The default here is `+1`, the printed sign.
- **Integration.** Fixed-step RK4 at 0.1 ms (the paper's step) with the delayed states read from
  a history buffer (`delay_interp`: interpolated inside the step, or held).
- **Initial history** (`history`): zero, or the equilibrium for the inputs at t = 0.

`STNGPeRate(params, lanes, p0, u2_0)` steps any number of independent copies at once;
`step(u1, p, u2)` takes the stimulation (held over the step) and the cortical and striatal inputs
(held, or given at the step's start, midpoint and end). Tests: `test_holgado2010.py`.

## Many seeds and settings at once (optional JAX backend)

`build(params, lanes, backend="jax")` gives `STNGPeRateJax` (`jaxrate.py`, `uv sync --group gpu`): the same
model on a CPU or GPU, with one `Params` per lane if you like, and a compiled time loop. NumPy stays
the default and the reference.

**It matches our own NumPy version** in float64 and float32: 29 of 29 measures over 64 seeds, and within 1e-9
spk/s at every step when both get the same noise in float64. One of the 29, a peak frequency, is weak evidence. That
compares two versions of ours with each other, not with the paper. The rules, results and speeds are in
[PARITY.md](PARITY.md).

```python
from plants.parkinsons.holgado2010 import Params, build

settings = [Params(c12=c) for c in (2.0, 3.0, 4.0)]
plant = build(settings, backend="jax")            # platform="cpu" | "gpu", dtype="float64" | "float32"
out = plant.run(50_000, p_in=42.0, u2=60 / 139.4, noise_sd=(1.0, 1.0), seeds=[0, 1, 2], record_every=10)
out["x1"]                                         # (5000, 3)
```

Inputs that change in time go in as `drive(t_ms)`, a closed loop as `control(state, x1, x2, k)`, both
JAX functions. The controller of Join et al. (2025) and its biomarker filter are not ported.
