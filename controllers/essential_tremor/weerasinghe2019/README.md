# controllers/essential_tremor/weerasinghe2019

Two strategies from Weerasinghe, Duchet, Cagnan, Brown, Bick & Bogacz (2019, PLOS Comput Biol 15:e1006575, CC BY 4.0,
[doi](https://doi.org/10.1371/journal.pcbi.1006575)), on the shared interfaces (`adapters/`).

| Controller | Does | Reads |
| --- | --- | --- |
| `PhaseLocked` | one pulse each time the tremor's phase passes a target phase | `psi_rad` |
| `HybridDBS` | the same while the tremor is weak, and a high-frequency train while its amplitude is above a threshold | `rho` and `psi_rad` |

**State: built, with nothing to compare yet.** We found no simulation of the hybrid strategy in the paper, and no values for its threshold,
pulse rate, intensities or target phase. So every setting is a required argument, and our tests only check that the rules do what they say.

The paper also describes adaptive DBS as a train above a threshold and nothing below it. That's
[`SingleThreshold`](../../parkinsons/baselines/README.md).

They run on [the paper's own circuit](../../../plants/essential_tremor/weerasinghe2019/README.md), which hands them the amplitude and phase directly.
A real device would have to estimate both.
