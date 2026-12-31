# controllers/parkinsons/detorakis2015

**In progress. A difference here may well be ours, not the paper's.** How far along it is:
[the Parkinson's page](../../../docs/parkinsons.md#detorakis-et-al-2015).

The closed-loop controller of Detorakis, Chaillet, Palfi & Senova (2015, CC BY), written from the
paper. `licenses.yaml`: `controller.detorakis2015`.

`FieldProportional` (`field_proportional.py`) is proportional rate stimulation of a neural field,
u = -k_c (z(t - T) - z_ref), per node or one light source for all (Eq. 2, 5, 6). It runs on
`plants/parkinsons/detorakis2015`; `adapters/detorakis2015_panels.py` runs the paper's protocols.
