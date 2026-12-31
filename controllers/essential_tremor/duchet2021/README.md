# controllers/essential_tremor/duchet2021

The two controllers of Duchet, Weerasinghe, Bick & Bogacz (2021, J Neural Eng 18:046023, CC BY 4.0), on the shared interfaces
(`adapters/`). Both give one pulse per tremor cycle.

| Controller | Does | Reads |
| --- | --- | --- |
| `PhaseSpaceStim` | looks up where the brain activity is, and stimulates if a pulse helps now and waiting promises nothing better (Algorithm 2, Eq. 5). What a pulse does where comes from an isostable or a Hilbert amplitude field (`adapters/amplitude_fields.py`) | `E` and `I` |
| `PhaseLockedPulse` | stimulates at a fixed phase of the tremor (section 2.4); the paper compares the first one with it | `E` |

`threshold` turns on the zero-crossing rule of an earlier paper by the group (Duchet, Weerasinghe, Cagnan et al. 2020, appendix 7), which the
2021 paper cites for its tracker. It's off by default; our comparisons use it.

They run on [the paper's own circuit](../../../plants/essential_tremor/duchet2021/README.md). That page has the scores so far, where every
setting comes from, and what we chose ourselves.
