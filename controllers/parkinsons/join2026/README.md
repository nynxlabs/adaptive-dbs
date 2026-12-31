# controllers/parkinsons/join2026

**In progress. A difference here may well be ours, not the paper's.** How far along it is:
[the Parkinson's page](../../../docs/parkinsons.md#nevado-holgado-et-al-2010).

The model-free controller of Join, Orłowski, Chaillet, Lowery, Mounier & Fliess (2025, CC BY), written
from the paper only. `licenses.yaml`: `controller.join2026`. The folder has the same name as our other files for
this paper, such as `adapters/join2026_panels.py`.

`ModelFreeIP` (`model_free_ip.py`) is an intelligent proportional (iP) law on the ultra-local model
dy/dt = F + alpha u, with F estimated online: a first-order filter, Eq. 2's moving window, or the
one-sample estimate that makes it a sampled PI. It reads the beta peak-to-peak readout
`adapters/beta_p2p.py` on `plants/parkinsons/holgado2010`. What we chose where we couldn't find a value is in
the docstring of `model_free_ip.py`.
