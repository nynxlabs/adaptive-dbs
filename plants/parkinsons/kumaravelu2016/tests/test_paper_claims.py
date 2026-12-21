"""Qualitative checks against claims the paper states (slow: a few minutes of CPU).

    timeout 1800 uv run pytest -m slow plants/parkinsons/kumaravelu2016
"""
import pytest

from plants.parkinsons.kumaravelu2016 import simulate

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def rates():
    out = {}
    for state in ("healthy", "pd"):
        res = simulate({"state": state, "n_networks": 2}, 2016, 2000.0)
        out[state] = {p: float(r.mean()) for p, r in res["rates"].items()}
    return out


def test_gpe_rate_falls_in_pd(rates):  # claim.rate_gpe (§3.5, Fig. 6)
    assert rates["pd"]["gpe"] < rates["healthy"]["gpe"]


def test_gpi_rate_rises_in_pd(rates):  # claim.rate_gpi
    assert rates["pd"]["gpi"] > rates["healthy"]["gpi"]

