"""Checks of the parts against the paper's equations and hand-worked cases. Nothing here is a result."""

import numpy as np
import pytest

from plants.parkinsons.huang2026 import cells, params, parts

FREE = {"i_app": 1.3, "i_poisson": 0.7, "i_syn": 0.4, "i_gap": -0.2, "i_dbs": 5.0}
RUN = {
    "PY": lambda y: cells.py(y, i_app=1.3, i_poisson=0.7, i_syn=0.4),
    "LTS": lambda y: cells.lts(y, i_app=1.3, i_syn=0.4),
    "cFS": lambda y: cells.cfs(y, i_app=1.3, i_syn=0.4),
    "TC": lambda y: cells.tc(y, i_syn=0.4),
    "RE": lambda y: cells.re(y, i_syn=0.4),
    "sFS": lambda y: cells.sfs(y, i_gap=-0.2, i_syn=0.4),
    "dMSN": lambda y: cells.msn(y, direct=True, pd=False, i_syn=0.4),
    "iMSN": lambda y: cells.msn(y, direct=False, pd=True, i_syn=0.4),
    "GPe": lambda y: cells.gp(y, i_app=1.3, i_syn=0.4),
    "GPi": lambda y: cells.gp(y, i_app=1.3, i_syn=0.4),
    "STN": lambda y: cells.stn(y, i_app=1.3, i_dbs=5.0, i_syn=0.4),
}


def _rates(m, m2, h, h2, n, n2):
    """The table's Na and K rates; the arguments are the offsets added to V."""
    return {
        "m": f"0.32*(V+{m})/(1-exp(-(V+{m})/4))*(1-m) - 0.28*(V+{m2})/(exp((V+{m2})/5)-1)*m",
        "h": f"0.128*exp(-(V+{h})/18)*(1-h) - 4/(1+exp(-(V+{h2})/5))*h",
        "n": f"0.032*(V+{n})/(1-exp(-(V+{n})/5))*(1-n) - 0.5*exp(-(V+{n2})/40)*n",
    }


M_GATE = "0.0003209*(V+30)/(1-exp(-(V+30)/9))*(1-{x}) - 0.0003209*(V+30)/(exp((V+30)/9)-1)*{x}"
CORTEX = "50*m**3*h*(V-100) - 80*n**4*(V+100) - 0.1*(V+61)"
GP_T = "0.5*(1/(1+exp(-(V+57)/2)))**3*r*(V-120)"
GP_L = "0.15*(1/(1+exp(-(V+35)/2)))**2*(V-120)"
TAU_HN = "(0.05+0.27/(1+exp((V+40)/12)))"
STN_T = ("0.5*(1/(1+exp(-(V+63)/7.8)))**3*(1/(1+exp(-(r-0.4)/0.1))-1/(1+exp(4)))**2*(V-140)")


def _msn(g_m, g_kir):
    return {
        "V": f"-100*m**3*h*(V-50) - 80*n**4*(V+100) - 0.1*(V+67) - {g_m}*M*(V+100)"
             f" - 4.25e-7*mL**2*hL*2*96489*V*74.87*V*q(V) - {g_kir}*(V+82)/(1+exp((V+102)/13)) - i_syn",
        **_rates(54, 27, 50, 27, 52, 57), "M": M_GATE.format(x="M"),
        "mL": "(1/(1+exp(-(V+33)/6.7))-mL)*(0.1194*(V+8.124)/(exp((V+8.124)/9.005)-1)+2.97*exp(V/31.4))",
        "hL": "(1/(1+exp(-(V+13.4)/11.9))-hL)/14.77"}


_GP = {
    "V": f"i_app - 120*(1/(1+exp(-(V+37)/10)))**3*h*(V-55) - 30*n**4*(V+80) - 0.1*(V+65) - {GP_T} - {GP_L}"
         " - 10*(V+80)*Ca/(Ca+10) - i_syn",
    "h": f"0.05*(1/(1+exp((V+58)/12))-h)/{TAU_HN}", "n": f"0.1*(1/(1+exp(-(V+50)/14))-n)/{TAU_HN}",
    "r": "(1/(1+exp((V+70)/2))-r)/30", "Ca": f"1e-4*(-{GP_T}-{GP_L}-15*Ca)"}

TABLE_S1 = {  # typed out a second time, straight from the table
    "PY": {"V": f"i_app - {CORTEX} - 2*mK*(V+100) + i_poisson - i_syn", **_rates(54, 27, 50, 27, 52, 57),
           "mK": M_GATE.format(x="mK")},
    "LTS": {"V": f"i_app - {CORTEX} - 2*mK*(V+100) - i_syn", **_rates(54, 27, 50, 27, 52, 57),
            "mK": M_GATE.format(x="mK")},
    "cFS": {"V": f"i_app - {CORTEX} - i_syn", **_rates(54, 27, 50, 27, 52, 57)},
    "TC": {"V": "-90*m**3*h*(V-50) - 80*n**4*(V+100) - 0.01*(V+70) - 0.0172*(V+100)"
                " - 2*(1/(1+exp(-(V+59)/6.2)))**2*hT*(V-120) - 0.25*hF*hS*(V+40) - i_syn",
           **_rates(22, -5, -2, -5, 10, 15),
           "hT": "(1/(1+exp((V+83)/4))-hT)/((30.8+(211.4+exp((V+115.2)/5))/(1+exp((V+86)/3.2)))/3.73)",
           "hF": "(1/(1+exp((V+68.9)/6.5))-hF)/exp((V+183.6)/15.24)",
           "hS": "(1/(1+exp((V+68.9)/6.5))-hS)/(exp((V+158.6)/11.2)/exp((V+75)/5.5))"},
    "RE": {"V": "-200*m**3*h*(V-50) - 20*n**4*(V+100) - 0.05*(V+90) - 3*mT**2*hT*(V-120) - i_syn",
           **_rates(42, 15, 38, 15, 40, 45),
           "mT": "(1/(1+exp(-(V+54)/7.4))-mT)/(0.44+0.15/(exp((V+29)/10)+exp(-(V+104)/15)))",
           "hT": "(1/(1+exp((V+82)/5))-hT)/(22.7+0.27/(exp((V+50)/4)+exp(-(V+409)/50)))"},
    "sFS": {"V": "-112.5*(1/(1+exp(-(V+24)/11.5)))**3*h*(V-50) - 225*n**2*(V+90) - 0.1*(V+70)"
                 " - 6*mD**3*hD*(V+90) - i_gap - i_syn",
            "h": "(1/(1+exp((V+58.3)/6.7))-h)/(0.5+14/(1+exp((V+60)/12)))",
            "n": "(1/(1+exp(-(V+12.4)/6.8))-n)/((0.087+11.4/(1+exp((V+14.6)/8.6)))*(0.087+11.4/(1+exp(-(V-1.3)/18.7))))",
            "mD": "(1/(1+exp(-(V+50)/20))-mD)/2", "hD": "(1/(1+exp((V+70)/6))-hD)/150"},
    "dMSN": _msn(2.0, 0.175),
    "iMSN": _msn(1.2, 0.14),
    "GPe": _GP,
    "GPi": _GP,
    "STN": {"V": f"i_app - 37*(1/(1+exp(-(V+30)/15)))**3*h*(V-55) - 45*n**4*(V+80) - 2.25*(V+60) - {STN_T}"
                 " - 2*c**2*(V-140) - 20*(V+80)*Ca/(Ca+15) - i_syn + i_dbs",
            "h": "0.75*(1/(1+exp((V+39)/3.1))-h)/(1+500/(1+exp((V+57)/3)))",
            "n": "0.75*(1/(1+exp(-(V+32)/8))-n)/(1+100/(1+exp((V+80)/26)))",
            "r": "0.2*(1/(1+exp((V+67)/2))-r)/(7.1+17.5/(1+exp((V+68)/2.2)))",
            "c": "0.08*(1/(1+exp(-(V+20)/8))-c)/(1+10/(1+exp((V+80)/26)))",
            "Ca": f"3.75e-5*(-{STN_T}-2*c**2*(V-140)-22.5*Ca)"},
}


def _q(v):
    """The table's four branches, one voltage at a time."""
    def one(x):
        k = 74.87 * x
        if x <= -9 or x == 0:
            return 0.0
        if -k > 80:
            return 1e-6
        if -k < -80:
            return 2e-3
        return (2e-3 - 1e-6 * np.exp(-k)) / (1 - np.exp(-k))
    return np.vectorize(one, otypes=[float])(v)


def _random_states(population, n=400):
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, (len(cells.STATES[population]), n))
    y[0] = rng.uniform(-95, 45, n)
    return y


@pytest.mark.parametrize("population", cells.STATES)
def test_cells_match_the_equations(population):
    y = _random_states(population)
    names = dict(zip(cells.STATES[population], y)) | FREE | {"exp": np.exp, "q": _q}
    ours = RUN[population](y)
    assert TABLE_S1[population].keys() == set(cells.STATES[population])
    for i, name in enumerate(cells.STATES[population]):
        expected = eval(TABLE_S1[population][name], {"__builtins__": {}}, names)
        np.testing.assert_allclose(ours[i], expected, rtol=1e-9, atol=1e-12, err_msg=f"{population} {name}")


@pytest.mark.parametrize("population", cells.STATES)
def test_finite_and_smooth_at_the_singular_voltages(population):
    # the rates are 0/0 at these voltages, and we use the limits
    v = np.array([-54.0, -52, -42, -40, -30, -27, -22, -15, -10, -8.124, 0, 5])
    y = np.repeat(np.full((len(cells.STATES[population]), 1), 0.3), v.size, axis=1)
    y[0] = v
    at = RUN[population](y)
    y[0] = v + 1e-7
    assert np.isfinite(at).all()
    np.testing.assert_allclose(at, RUN[population](y), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("population", cells.STATES)
def test_settled_gates_do_not_move(population):
    y = cells.settled(population, np.array([-85.0, -60.0, -20.0]))
    assert y.shape == (len(cells.STATES[population]), 3)
    np.testing.assert_allclose(RUN[population](y)[1:], 0, atol=1e-12)


def test_missing_inputs_have_no_default():
    y = cells.settled("PY", -65.0)
    with pytest.raises(TypeError):
        cells.py(y, i_app=1.8, i_syn=0.0)  # we haven't found the Poisson input
    with pytest.raises(TypeError):
        cells.tc(cells.settled("TC", -65.0))  # nor the synaptic current
    with pytest.raises(TypeError):
        parts.dbs_current(0.0)  # nor the order of the phases


def test_input_signs():
    y = cells.settled("STN", -60.0)
    base = cells.stn(y, i_app=0, i_dbs=0, i_syn=0)[0]
    assert cells.stn(y, i_app=2, i_dbs=0, i_syn=0)[0] == pytest.approx(base + 2)
    assert cells.stn(y, i_app=0, i_dbs=2, i_syn=0)[0] == pytest.approx(base + 2)
    assert cells.stn(y, i_app=0, i_dbs=0, i_syn=2)[0] == pytest.approx(base - 2)


def test_gap_current():
    v = np.array([-60.0, -70.0, -50.0])
    coupled = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    assert cells.gap_current(v, coupled) == pytest.approx([0.0, -1.0, 1.0])


def test_gate_rates():
    assert parts.gate_rate("PY", 0.5, 200.0) == pytest.approx(5 - 0.25)  # wide open: 10 (1 - R) - R / 2
    assert parts.gate_rate("RE", 0.5, 200.0) == pytest.approx(2 - 0.1)
    assert parts.gate_rate("RE", 0.5, 200.0, anesthesia=4) == pytest.approx(2 - 0.025)
    assert parts.gate_rate("PY", 0.5, -200.0, anesthesia=4) == pytest.approx(-0.25)  # A leaves AMPA alone
    assert parts.gate_rate("GPe", 0.5, -37.0) == pytest.approx(0.5 - 0.02)  # half open at -37 mV
    assert parts.gate_rate("GPe", 0.5, -200.0, anesthesia=4) == pytest.approx(-0.005)
    with pytest.raises(ValueError):
        parts.gate_rate("STN", 0.5, 0.0)


@pytest.mark.parametrize("population", ["GPi", "STN"])
def test_one_kick_peaks_at_k(population):
    # our choice for r_dt: R follows a 5 ms alpha function whose peak is k
    dt, r, z, trace = 0.001, 0.0, parts.kick(population), []
    for _ in range(20_000):
        dr, dz = parts.kicked_gate_rate(population, r, z)
        r, z = r + dt * dr, z + dt * dz
        trace.append(r)
    assert max(trace) == pytest.approx(parts.KICK_K[population], rel=1e-3)
    assert (np.argmax(trace) + 1) * dt == pytest.approx(5, abs=0.02)
    assert parts.kicked_gate_rate("STN", 1.0, 0.0, anesthesia=4)[1] == pytest.approx(-0.04)
    assert parts.kicked_gate_rate("GPi", 1.0, 0.0, anesthesia=4)[1] == pytest.approx(-0.01)


def test_table_1():
    # each receiving cell can find its partners, and nothing is wired to the STN but the GPe
    for (pre, post), c in params.CONNECTIONS.items():
        if pre != "RET":
            pool = params.N_CELLS[pre] / (params.CORTICAL_AREAS if pre in ("PY", "LTS", "cFS") else 1)
            assert c.inputs <= pool, (pre, post)
    assert [pre for pre, post in params.CONNECTIONS if post == "STN"] == ["GPe"]
    assert len(params.CONNECTIONS) == 36


def test_pd_factors():
    g = params.conductance
    assert g("PY", "sFS", pd=True) == pytest.approx(0.2793)
    assert g("sFS", "iMSN", pd=True) == pytest.approx(0.088)
    assert g("GPe", "STN", pd=True) == g("GPe", "STN", pd=False) == 0.5
    assert g("TC", "dMSN", pd=False) == 0.056
    assert g("TC", "dMSN", pd=True, striatal_input=0.9) == pytest.approx(0.0504)
    with pytest.raises(ValueError, match="needs striatal_input"):
        g("PY", "iMSN", pd=True)
    with pytest.raises(ValueError, match="outside"):
        g("PY", "iMSN", pd=True, striatal_input=0.9)


def test_applied_current():
    x = parts.applied_current(np.random.default_rng(1), "STN", 200_000, pd=True)
    assert x.mean() == pytest.approx(23, abs=0.01)
    assert x.var() == pytest.approx(0.1, rel=0.02)


@pytest.mark.parametrize("gap_ms", [0.0, 0.1])
def test_dbs_pulses(gap_ms):
    t = (np.arange(1_000_000) + 0.5) * 0.001  # 1 s
    i = parts.dbs_current(t, positive_first=True, gap_ms=gap_ms)
    assert i.sum() == pytest.approx(0, abs=5000 * 130)  # balanced to one sample a pulse
    assert set(np.unique(i)) == {-5000.0, 0.0, 5000.0}
    assert np.count_nonzero(np.diff((i > 0).astype(int), prepend=0) == 1) == 130
    assert (i > 0).sum() / 130 * 0.001 == pytest.approx(0.06, abs=0.001)
    assert (parts.dbs_current(t, positive_first=False, gap_ms=gap_ms) == -i).all()


def test_readouts():
    assert parts.spike_steps([-60, -1, 0, 20, -5, 3]).tolist() == [2, 5]
    f = np.arange(0, 101, 0.5)
    assert parts.band_power(f, np.full(f.size, 2.0), params.BETA_HZ) == pytest.approx(34)
    assert parts.band_power(f, f, params.NARROW_HZ) == pytest.approx(160)
