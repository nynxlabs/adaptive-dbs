"""Amplitude fields against cases with a known answer: linear foci and a nonlinear one solved by hand."""
import numpy as np
import pytest

from adapters.amplitude_fields import (
    Focus,
    HilbertField,
    augmented_response,
    euler_scale,
    isostable_amplitude,
    isostable_amplitude_quick,
    oscillatory_power,
    response_field,
    same_coverage,
)

SIGMA, OMEGA = -1.5, 31.0
TIGHT = {"rtol": 1e-10, "atol": 1e-13}
X0 = np.array([0.3, 0.7])
# a sheared focus, so the eigenvector isn't circular
SHEAR = np.array([[1.0, 0.4], [0.0, 0.6]])
A = SHEAR @ np.array([[SIGMA, -OMEGA], [OMEGA, SIGMA]]) @ np.linalg.inv(SHEAR)
FOCUS = Focus.from_jacobian(X0, A)
POINTS = X0 + np.random.default_rng(0).uniform(-0.2, 0.2, (20, 2))


def linear(x):
    return (x - X0) @ A.T


def exact(x):
    """Section 2.2: twice the modulus of the first coordinate of X - X* in the eigenvector basis."""
    _, vectors = np.linalg.eig(A)
    return 2.0 * np.abs(np.linalg.solve(vectors, (x - X0).T.astype(complex))[0])


def test_focus():
    assert (FOCUS.sigma, FOCUS.omega) == pytest.approx((SIGMA, OMEGA))
    v = FOCUS.a - 1j * FOCUS.b
    assert A @ v == pytest.approx((SIGMA + 1j * OMEGA) * v) and np.linalg.norm(v) == pytest.approx(1.0)
    for bad in (np.diag([-1.0, -2.0]), -A):
        with pytest.raises(ValueError):
            Focus.from_jacobian(X0, bad)


@pytest.mark.parametrize("periods", [1, 5])
def test_isostable_of_a_linear_focus(periods):
    assert isostable_amplitude(linear, POINTS, FOCUS, periods, **TIGHT) == pytest.approx(exact(POINTS), rel=1e-6)


def test_isostable_of_a_nonlinear_focus():
    # radius rho' = SIGMA rho - c rho^3 at constant angular speed: rho ~ rho0 exp(SIGMA t) / sqrt(1 + c rho0^2 / |SIGMA|),
    # and the unit eigenvector (1, -i)/sqrt(2) makes r = sqrt(2) times the radius of the linear flow
    c = 20.0

    def flow(x):
        rho2 = (x**2).sum(-1, keepdims=True)
        return SIGMA * x - c * rho2 * x + OMEGA * np.stack([-x[..., 1], x[..., 0]], -1)

    focus = Focus.from_jacobian(np.zeros(2), np.array([[SIGMA, -OMEGA], [OMEGA, SIGMA]]))
    x = POINTS - X0
    rho2 = (x**2).sum(-1)
    want = np.sqrt(2 * rho2 / (1 + c * rho2 / abs(SIGMA)))
    # after a time t, Eq. 4 is still off by up to exp(2 SIGMA t) / 2: 9e-6 after 18 periods
    assert isostable_amplitude(flow, x, focus, 18, **TIGHT) == pytest.approx(want, rel=1e-4)
    assert not np.allclose(isostable_amplitude(flow, x, focus, 0.5, **TIGHT), want, rtol=1e-2)  # too few periods


def test_eulers_scale():
    for periods, dt in ((5, 0.001), (20, 0.001), (10, 0.0004)):
        got = isostable_amplitude_quick(linear, POINTS, FOCUS, periods, dt)
        assert got / exact(POINTS) == pytest.approx(euler_scale(SIGMA, OMEGA, periods, dt), rel=1e-6)
    # it grows without bound with n, so the full estimate uses Runge-Kutta, as the paper does (section 3.1)
    assert euler_scale(SIGMA, OMEGA, 60, 0.001) > 100 * euler_scale(SIGMA, OMEGA, 5, 0.001)


def test_hilbert_field_of_circles():
    axis = np.arange(-0.1, 0.1005, 0.01)
    t = np.arange(0, 20, 0.001)
    field = HilbertField(axis, axis, centre=0.0)
    for radius in (0.05, 0.08):
        field.add(radius * np.stack([np.cos(OMEGA * t), np.sin(OMEGA * t)], -1))
    out = field.field
    r = np.hypot(*np.meshgrid(axis, axis, indexing="ij"))
    seen = ~np.isnan(out)
    assert seen.any() and np.isnan(out[r < 0.03]).all() and np.isnan(out[r > 0.1]).all()
    assert np.abs(out[seen] - r[seen]).max() < 0.012   # to about a bin
    assert field.count.sum() == 2 * (len(t) - 2 * round(0.005 * len(t)) - 3)


def test_hilbert_centring():
    t = np.arange(0, 10, 0.001)
    x = np.stack([0.4 + 0.05 * np.cos(OMEGA * t), 0.5 + 0.05 * np.sin(OMEGA * t)], -1)
    axis = np.arange(0.3, 0.6, 0.01)
    mean, right, wrong = (HilbertField(axis, axis, centre=c) for c in ("mean", 0.4, 0.35))
    for f in (mean, right, wrong):
        f.add(x)
    assert np.nanmax(np.abs(mean.field - right.field)) < 2e-3
    assert np.nanmax(np.abs(wrong.field - right.field)) > 0.02


def test_response_field():
    first, second = np.arange(0, 1, 0.1), np.arange(3)
    field = np.repeat((first**2)[:, None], 3, 1)
    whole = response_field(field, first, 0.2)
    assert whole[:8, 0] == pytest.approx((first[:8] + 0.2) ** 2 - first[:8] ** 2) and np.isnan(whole[8:]).all()
    line = np.repeat((3 * first)[:, None], 3, 1)
    assert response_field(line, first, 0.05)[:9] == pytest.approx(np.full((9, 3), 0.15))
    field[4, 1] = np.nan
    holes = np.isnan(response_field(field, first, 0.2))
    assert holes[4, 1] and holes[2, 1] and not holes[3, 1]
    assert np.isnan(same_coverage(whole, field)[4, 1])


def test_algorithm_1():
    # a flow that moves one bin per step along the first axis
    first, second = np.arange(6.0), np.arange(2.0)
    g0 = np.repeat(np.array([-1.0, -0.5, -3.0, 2.0, np.nan, -0.7])[:, None], 2, 1)
    out = augmented_response(lambda x: np.broadcast_to([1.0, 0.0], x.shape), first, second, g0, 3.0, 1.0)
    assert out.shape == (6, 2, 4)
    assert out[0, 0].tolist() == [-1.0, 0.0, -3.0, 0.0]      # -0.5 is worse than now, 2 is harmful
    assert out[1, 1].tolist() == [-0.5, -3.0, 0.0, 0.0]      # the empty bin counts as 0
    assert out[3, 0] == pytest.approx([0.0, 0.0, -0.7, -0.7])  # beyond the axis: its last bin


def test_power_is_the_variance():
    x = np.random.default_rng(1).normal(2.0, 0.3, 1000)
    for v in (x, x[:-1]):
        assert oscillatory_power(v, 0.001) == pytest.approx(v.var())
