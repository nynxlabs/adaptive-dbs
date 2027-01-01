"""The equations, checked against values worked out by hand. Nothing here is a simulation."""
import numpy as np
import pytest

from plants.parkinsons.nair2024 import params as P
from plants.parkinsons.nair2024 import parts as F


def test_dopamine_map():
    low, mid, high = (F.dopamine_map(da) for da in (0.1, 0.5, 0.9))
    assert (low.r_stn, low.r_gpe, low.w_sg, low.w_gs, low.i_gpe) == pytest.approx((10.0, 0.22, 7.92, 29.7, 3.0))
    assert (mid.r_stn, mid.r_gpe, mid.w_sg, mid.w_gs, mid.i_gpe) == pytest.approx((5.055, 10.11, 8.51, 114.95, 4.5))
    assert (high.r_stn, high.r_gpe, high.w_sg, high.w_gs, high.i_gpe) == pytest.approx((0.11, 20.0, 9.1, 200.2, 6.0))


@pytest.mark.parametrize("da", [0.0, 1.0])
def test_dopamine_map_refuses_other_levels(da):
    with pytest.raises(ValueError):
        F.dopamine_map(da)


def test_dopamine_map_at_half_gives_the_table_s_external_current():
    assert F.dopamine_map(0.5).i_gpe == pytest.approx(P.I_EXT["gpe"])


def test_izhikevich_rhs_and_reset():
    cell = P.CELL_2
    dv, du = F.izhikevich_rhs(-65.0, -13.0, cell, 20.0)
    assert (dv, du) == pytest.approx((169.0 - 325.0 + 13.0 + 140.0 + 20.0, 0.0))
    v, u, spiked = F.izhikevich_reset([10.0, 11.0], [1.0, 1.0], cell, v_peak=10.0)
    assert v.tolist() == [10.0, -65.0] and u.tolist() == [1.0, 3.0]
    assert spiked.tolist() == [False, True]


def test_lateral_weights():
    w = F.lateral_weights((2, 3), w_max=2.0, radius=4.0)
    assert w.shape == (6, 6) and np.allclose(w, w.T) and np.allclose(np.diag(w), 2.0)
    assert w[0, 5] == pytest.approx(2.0 * np.exp(-5 / 4))  # (0,0) to (1,2)


def test_value_and_pd_clamp():
    assert F.value([1, 2], [1, 2], sigma_v=0.3) == 1.0
    assert F.value([3, 4], [0, 0], sigma_v=5.0) == pytest.approx(np.exp(-1))
    assert F.value_difference(0.9, 0.1) == pytest.approx(0.8)
    assert F.value_difference(0.9, 0.1, da_low=0.5) == 0.5
    assert F.value_difference(0.1, 0.9, da_low=0.5) == pytest.approx(-0.8)


def test_gpi_and_cann_output():
    assert F.gpi_output(1.0, 3.0, a_d1=P.A_D1, a_d2=P.A_D2) == pytest.approx(13.5)
    g = F.cann_output([1.0, -2.0], b=0.5, n=2.0)
    assert g == pytest.approx(np.array([1.0, 4.0]) / (1 + 2 * np.pi / 4 * 0.5 * 5))


ARM = F.Arm(l_sh=3.0, l_el=2.0, a_sh=1.0, b_sh=1.0, a_el=0.5, b_el=0.5)  # made-up lengths


def test_arm_at_equal_activations_is_a_right_angle_at_both_joints():
    theta = F.joint_angles([0.4, 0.4, 0.7, 0.7])
    assert theta == pytest.approx([np.pi / 2, np.pi / 2])
    assert F.hand_position(theta, ARM) == pytest.approx([-2.0, 2.0])
    assert F.muscle_lengths(theta, ARM) == pytest.approx(np.sqrt([2, 2, 0.5, 0.5]))


def test_arm_at_full_antagonist():
    theta = F.joint_angles([0, 1, 0, 1])  # both angles 0
    assert theta == pytest.approx([0, 0])
    assert F.muscle_lengths(theta, ARM) == pytest.approx([2, 0, 1, 0])
    assert F.hand_position(theta, ARM) == pytest.approx([4, 0])


def test_dbs_spread():
    s = F.dbs_spread((5, 5), centre=(2, 2), sigma=2.0)
    assert s[2, 2] == 1.0 and s[2, 4] == pytest.approx(np.exp(-1)) and np.allclose(s, s.T)


def test_phase_and_synchrony():
    t = np.array([-1.0, 0.0, 2.5, 5.0, 10.0])
    phase = F.spike_phase([0.0, 10.0], t)
    assert np.isnan(phase[[0, 4]]).all()
    assert phase[1:4] == pytest.approx([0, np.pi / 2, np.pi])
    assert np.isnan(F.spike_phase([3.0], t)).all()
    inside = phase[1:4]
    assert F.synchrony([inside, inside]) == pytest.approx([1, 1, 1])
    assert F.synchrony([inside, inside + np.pi]) == pytest.approx([0, 0, 0], abs=1e-12)
    assert np.isnan(F.synchrony([[0.0], [np.nan]])).all()
