"""The values from Park et al. 2011, and that the set stays incomplete until the rest has a source."""
from dataclasses import fields

import numpy as np
import pytest

import adapters.dovzhenok2013_panels as panels
from plants.parkinsons.dovzhenok2013 import park2011 as park


def test_printed_values():
    got = {(part, name): p.value for part, d in park.PRINTED.items() for name, p in d.items()}
    assert got == {("stn", "g_Na"): 50, ("stn", "g_K"): 40, ("stn", "I_app"): 10, ("gpe", "eps"): 0.0055, ("gpe", "k_Ca"): 3,
                   ("gpe_to_stn", "beta"): 0.14, ("stn_to_gpe", "g"): 0.4}
    assert park.PHI == {"stn": {"n": 5, "h": 5, "r": 2}, "gpe": {"n": 0.3, "h": 0.1}}


def test_a_reading_of_ours_says_so():
    for d in park.PRINTED.values():
        for p in d.values():
            assert p.label in (park.STATED, park.INFERRED) and bool(p.reading) == (p.label == park.INFERRED)


def test_every_parameter_is_printed_swept_or_missing():
    gaps = park.missing()
    for part, cls in park.PARTS.items():
        parts = [set(park.PRINTED[part]), set(park.SWEPT.get(part, ())), set(gaps[part])]
        assert set.union(*parts) == {f.name for f in fields(cls)}
        assert sum(map(len, parts)) == len(fields(cls))
    assert "C" in gaps["stn"] and "tau_n" in gaps["stn"] and "H_inf" in gaps["gpe_to_stn"]


def test_synaptic_activation_form():
    f = park.H_inf(-30.0, 2.0)
    assert f(np.array(-30.0)) == pytest.approx(0.5) and f(np.array(-28.0)) == pytest.approx(1 / (1 + np.exp(-1)))


def test_a_panel_stops_and_names_the_gaps():
    with pytest.raises(park.IncompleteParameters, match="stn: C, g_L"):
        panels.load_params({"params": "plants.parkinsons.dovzhenok2013.park2011:network_params"})
