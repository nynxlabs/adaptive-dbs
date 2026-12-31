# controllers/parkinsons/fleming2020selftuning

**In progress. A difference here may well be ours, not the paper's.** How far along it is:
[the Parkinson's page](../../../docs/parkinsons.md#fleming-dunn--lowery-2020).

The self-tuning controller of Fleming, Orłowski, Lowery & Chaillet (2020, CC BY), written from the paper
only. `licenses.yaml`: `controller.fleming2020selftuning`. The folder name keeps it apart from
Fleming, Dunn & Lowery 2020, the circuit it runs on ([`extras/fleming2020/`](../../../extras/fleming2020/README.md)).

`SelfTuningController` (`self_tuning.py`) follows Eq. (9): amplitude mu = theta x beta ARV, with the
gain theta adapting (tau_theta dtheta/dt = half-wave rectified error - sigma theta), or held fixed
(their proportional comparators), or 0 (DBS off). It logs theta and mu every call (`last`).

tau_theta = 0.1 s and sigma = 0.00875 are the paper's values. What we chose where we couldn't find a value
is in the docstring of `self_tuning.py`. The scenarios and measures are in
`adapters/scenarios/fleming2020_selftuning.py`.
