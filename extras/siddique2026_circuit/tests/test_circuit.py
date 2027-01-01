"""The netlist is our reading of Fig. 1 + Tables I-II, and the measurements are right on made-up traces. The last tests need ngspice and the kit."""
import shutil

import numpy as np
import pytest

from controllers.parkinsons.siddique2026.silif import SilifNeuron
from extras.siddique2026_circuit.circuit import SAVE, SIZES, WIRING, Setup, netlist, pdk_dir, read_raw, run_deck
from extras.siddique2026_circuit.measure import compare, crossings, measure, model_cycle, sensible, spikes, stopped
from extras.siddique2026_circuit.study import solve

# a second reader's list, made separately: gate, and the two channel ends as a set
SECOND_READER = {"M1": ("vleak", {"vmem", "0"}), "M2": ("vrefn", {"vmem", "0"}), "M3": ("vmem", {"vdd", "vcomp"}),
                 "M4": ("vth", {"vcomp", "0"}), "M5": ("vcomp", {"vdd", "n1"}), "M6": ("vcomp", {"n1", "0"}),
                 "M7": ("vrf", {"vrefn", "0"}), "M8": ("n1", {"vdd", "sout"}), "M9": ("n1", {"sout", "0"}),
                 "M10": ("n1", {"sout", "vrefn"})}
TABLE_I = {"M1": ("nfet", 1.20, 0.50), "M2": ("nfet", 1.20, 0.50), "M3": ("nfet", 1.20, 0.15), "M4": ("nfet", 1.20, 0.15),
           "M5": ("pfet", 0.60, 0.15), "M6": ("nfet", 0.60, 0.15), "M7": ("nfet", 0.50, 0.15), "M8": ("pfet", 1.20, 0.25),
           "M9": ("nfet", 1.20, 0.25), "M10": ("pfet", 0.55, 0.15)}


def elements(deck):
    """Element lines of a deck: name -> fields."""
    return {f[0]: f[1:] for f in (x.split() for x in deck.splitlines()) if f and f[0][0] in "XVIC"}


def test_deck_matches_the_second_reader_and_table_i():
    e = elements(netlist(Setup(), lib=""))
    ammeter = {"vdd3": "vdd", "vdd5": "vdd", "vdd8": "vdd"}
    for m, (gate, ends) in SECOND_READER.items():
        d, g, s, body, model, w, l, *_ = e["X" + m]
        kind = TABLE_I[m][0]
        assert g == gate and {ammeter.get(x, x) for x in (d, s)} == ends, m
        assert model == f"sky130_fd_pr__{kind}_01v8" and (float(w[2:]), float(l[2:])) == TABLE_I[m][1:], m
        assert body == ("0" if kind == "nfet" else "vdd"), m
    assert SIZES == TABLE_I and set(WIRING) == set(SECOND_READER)
    for a in ammeter:
        assert ["vdd", a, "0"] in e.values()


def test_deck_carries_table_ii():
    e = elements(netlist(Setup(v_rf=0.3), lib=""))
    assert e["Vdd"] == ["vdd", "0", "1.8"] and e["Vth"] == ["vth", "0", "0.5"] and e["Vleak"] == ["vleak", "0", "0.4"]
    assert e["Vrf"] == ["vrf", "0", "0.3"] and e["Isyn"][:2] == ["vdd", "vmem"] and float(e["Isyn"][2]) == 10e-9
    assert float(e["Cmem"][2]) == float(e["Crf"][2]) == 1e-12


def test_numpy_numbers_stay_out_of_the_deck():
    s = Setup(v_rf=np.float64(0.26), i_syn=np.float64(10e-9), t_stop=np.float64(0.5), max_step=np.float64(1e-6))
    assert netlist(s, lib="") == netlist(Setup(max_step=1e-6), lib="") and "np." not in repr(s)


def test_alternatives_change_only_their_line():
    base = netlist(Setup(), lib="").splitlines()
    for kw, starts in (({"m3_body": "vcomp"}, "XM3"), ({"m10_body": "sout"}, "XM10")):
        diff = [b for a, b in zip(base, netlist(Setup(**kw), lib="").splitlines()) if a != b]
        assert len(diff) == 1 and diff[0].startswith(starts)
    assert "Cload sout 0 1e-13" in netlist(Setup(c_load=100e-15), lib="") and "Cload" not in netlist(Setup(), lib="")
    with pytest.raises(ValueError):
        Setup(corner="typical")


def square(period, width, n=6):
    """A trace whose SOUT has n pulses."""
    t, y = [0.0], [0.0]
    for k in range(1, n + 1):
        for dt, v in ((0, 0.0), (1e-9, 1.8), (width, 1.8), (width + 1e-9, 0.0)):
            t.append(k * period + dt)
            y.append(v)
    return {"time": np.array(t), "v(sout)": np.array(y)}


def test_spikes_on_a_made_up_trace():
    up, width = spikes(square(5e-3, 20e-6), Setup())
    assert len(up) == 6 and np.allclose(np.diff(up), 5e-3) and np.allclose(width, 20e-6)
    assert np.allclose(crossings(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0]), 0.25, False), 1.75)


def test_the_model_against_itself_differs_by_nothing():
    s = Setup()
    m = model_cycle(s)
    assert m["rate_hz"] == pytest.approx(SilifNeuron(0.26).firing_rate(10e-9))
    assert m["v(vmem)"][0] == 0 and m["v(vmem)"].max() < 0.5 and m["v(vrefn)"][0] == pytest.approx(1.2)
    # the model's own cycle, twice over, as if the circuit had made it
    T = m["t"][-1]
    pulses = square(T, T / 1000, n=3)
    t = np.unique(np.concatenate([pulses["time"], *(k * T + 0.5e-9 + m["t"][1:-1] for k in (1, 2))]))
    up = spikes(pulses, s)[0]
    phase = np.clip((t - up[0]) % T, 0, T)
    tr = {"time": t, "v(sout)": np.interp(t, pulses["time"], pulses["v(sout)"]),
          "v(vmem)": np.interp(phase, m["t"], m["v(vmem)"]), "v(vrefn)": np.interp(phase, m["t"], m["v(vrefn)"])}
    c = compare(tr, s)
    assert c["nrms_vmem"] < 0.01 and c["nrms_vrefn"] < 0.01


def test_sensible_and_solve():
    good = {"outcome": "uneven", "n_spikes": 9, "isi_spread": 0.001, "sout_max": 1.8, "sout_min": 0.0}
    assert sensible(good, Setup()) and not sensible({**good, "sout_max": 1.0}, Setup()) and not sensible({**good, "outcome": "silent"}, Setup())
    assert solve([1, 10, 100], [10, 100, 1000], 31.6227766, True) == pytest.approx(3.16227766)
    assert solve([0.2, 0.3], [10, 20], 150, False) is None


def test_a_burst_that_dies_out_is_not_a_rate():
    up = np.array([0.2e-3, 5.2e-3, 6.0e-3, 6.5e-3])
    assert stopped(up, 0.5) and not stopped(up, 7e-3) and not stopped(up[:1], 0.5)
    assert not sensible({"outcome": "stopped", "n_spikes": 43, "isi_spread": 0.0, "sout_max": 1.8, "sout_min": 0.0}, Setup())


def test_read_raw(tmp_path):
    v = np.array([[0.0, 1.0], [0.5, 2.0], [1.0, 3.0]])
    (tmp_path / "x.raw").write_bytes(b"Title: x\nFlags: real\nNo. Variables: 2\nNo. Points: 3\nVariables:\n"
                                     b"\t0\ttime\ttime\n\t1\tV(a)\tvoltage\nBinary:\n" + v.tobytes())
    r = read_raw(tmp_path / "x.raw")
    assert np.array_equal(r["time"], v[:, 0]) and np.array_equal(r["v(a)"], v[:, 1])


needs_kit = pytest.mark.skipif(not shutil.which("ngspice") or not (pdk_dir() / ".complete").exists(), reason="needs ngspice and fetch.sh")


@needs_kit
def test_the_static_path_settles_low_and_flips():
    """With the loop cut and VMEM forced, SOUT is low at 0 V and high at VDD."""
    r = run_deck(netlist(Setup(), extra="Vforce vmem 0 0\nVoff vrefn 0 0", drop=("Isyn", "Cmem", "Crf", "M10")),
                 "dc Vforce 0 1.8 0.02", "v(vmem) v(sout)")
    assert r["v(sout)"][0] < 0.01 and r["v(sout)"][-1] > 1.79


@needs_kit
def test_our_loop_has_a_steady_level_between_the_rails():
    """What our loop settles to at 0.26 V and 10 nA, solved without any time stepping."""
    r = run_deck(netlist(Setup()), "op", "v(vmem) v(vrefn) v(sout)")
    assert r["v(vmem)"][0] == pytest.approx(1.447, abs=0.005) and r["v(vrefn)"][0] == pytest.approx(0.415, abs=0.005)
    assert 0.5 < r["v(sout)"][0] < 1.3


@needs_kit
def test_our_loop_fires_a_burst_and_rests():
    m, _ = measure(Setup(t_stop=0.1))
    assert m["outcome"] == "stopped" and m["rate_hz"] == 0 and m["last_spike_s"] < 0.02
    assert m["end_state"]["v(vmem)"] == pytest.approx(1.447, abs=0.005) and max(m["end_drift_v"].values()) < 1e-3


@needs_kit
def test_the_short_model_list_changes_nothing():
    """Our cut-down corner against the kit's own `.lib tt` entry, bit for bit."""
    s = Setup(t_stop=0.01)
    whole = f'.lib "{pdk_dir()}/libs.tech/ngspice/sky130.lib.spice" tt'
    a, b = (run_deck(netlist(s, extra=".ic v(vmem)=0 v(vrefn)=0", lib=x), "tran 1u 0.01 0 1e-5 uic", SAVE) for x in (None, whole))
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
