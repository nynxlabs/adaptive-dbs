# Patches to the Fleming 2020 model code

These patches change the model code of John E. Fleming, Eleanor Dunn and Madeleine M. Lowery, from
<https://github.com/John-E-Fleming/Parkinsons_Cortical_Basal_Ganglia_Network_Model> at commit
`ab1d9da88ce88516f57148e9957ff7a6ceb09801`. That code is GPL-3.0, and so are the patches
([LICENSE](../LICENSE)). They quote the authors' lines around each change; the changes are ours
(nynxlabs LLC).

| Patch | Changed on | What it does |
|---|---|---|
| `0001-runnable-dbs-off.patch` | 2026-11-06 | output folder, controller, runtime and modulation files as settings; `allow_pickle` for the spike file |
| `0002-pulse-schedule.patch` | 2026-12-06 | LFP sampling interval and pulse schedules |
| `0003-external-stepping.patch` | 2026-12-07 | external stepping and bounded memory |
| `0004-checkpoints.patch` | 2026-12-11 | hooks to save and resume a stepped run |

Dates are from this repository's git history. [The module's README](../README.md#patches) describes
each patch in full.

The credit is here and not inside the `.patch` files because saved runs are keyed on those files'
bytes: any edit, even a comment, makes `runner.py` refuse to run until the patches are re-applied,
and stops it from reusing earlier runs.
