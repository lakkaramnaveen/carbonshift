import numpy as np
import pytest

from carbonshift import internal_signal as isg


def _signal(days=20, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(24 * days)
    return 300 - 120 * np.cos(2 * np.pi * t / 24) + rng.normal(0, 25, t.size)


def test_internal_signal_is_flattened_max():
    ci = _signal()
    m = isg.internal_signal(ci, 0.5, 1.42).reshape(-1, 24)
    days = ci.reshape(-1, 24)
    lam = isg.water_level(ci, 0.5, 1.42)
    assert np.all(m >= days - 1e-12)
    assert np.allclose(m.min(axis=1), lam)
    # k = 24 * 0.5 / 0.92 = 13.04: the 13 cleanest hours are full and take the water level
    srt = np.sort(days, axis=1)
    assert np.allclose(lam, srt[:, 13])
    assert np.allclose(np.sort(m, axis=1)[:, :14], lam[:, None])


@pytest.mark.parametrize("phi,cap", [(0.5, 1.2), (0.5, 1.42), (0.25, 2.0), (0.13, 1.42)])
def test_lp_duals_match_closed_form(phi, cap):
    ci = _signal(days=5, seed=1)
    m = isg.internal_signal(ci, phi, cap).reshape(-1, 24)
    for d, day in enumerate(ci.reshape(-1, 24)):
        assert np.allclose(isg.lp_duals(day, phi, cap), m[d], atol=1e-8)


def test_finite_difference_second_layer():
    ci = _signal(days=15, seed=2)
    r = isg.analyse(ci, 0.5, 1.42)
    naive, true = isg.nested_saving(ci, 0.5, 1.42, eps=1e-4)
    assert naive == pytest.approx(r.second_layer_naive)
    assert true == pytest.approx(r.second_layer_true, rel=1e-6)
    assert 0 < r.second_layer_kept < 1


def test_marginal_charge_of_extra_load_equals_signal():
    ci = _signal(days=3, seed=3)
    m = isg.internal_signal(ci, 0.5, 1.42).reshape(-1, 24)
    base = isg.facility_emissions(ci, 0.5, 1.42)
    eps = 1e-5
    for t in (0, 5, 12, 18):
        extra = np.zeros((3, 24))
        extra[1, t] = eps
        fd = (isg.facility_emissions(ci, 0.5, 1.42, extra) - base) / eps
        assert fd == pytest.approx(m[1, t], rel=1e-6)


def test_rent_identity_is_exact():
    ci = _signal(days=30, seed=4)
    for cap in (1.2, 1.42, 2.0):
        r = isg.analyse(ci, 0.5, cap)
        assert r.rent_per_day == pytest.approx(r.capacity_rent, rel=1e-9)
        assert r.rent_per_day > 0


def test_uncapped_internal_equals_grid():
    ci = _signal(days=4)
    # r = phi + h >= 24 phi: every day's work fits in the cleanest hour with room to spare
    m = isg.internal_signal(ci, 0.1, 1.0 + 10.0)
    assert np.allclose(m, ci)
    r = isg.analyse(ci, 0.1, 11.0)
    assert r.second_layer_kept == pytest.approx(1.0)


def test_kept_falls_with_filled_fraction_and_sine_endpoints():
    ci = _signal(days=30, seed=5)
    kept = [isg.analyse(ci, 0.5, 1.0 + h).second_layer_kept for h in (0.1, 0.2, 0.42, 1.0, 3.0)]
    assert all(a <= b + 1e-12 for a, b in zip(kept, kept[1:]))
    assert isg.kept_sine(0.0) == pytest.approx(1.0)
    assert isg.kept_sine(1.0) == pytest.approx(0.0, abs=1e-12)
    # exact on a dense pure sinusoid (many hours per day approximates the continuum)
    n = 2400
    t = np.arange(n)
    c = 300 - 100 * np.cos(2 * np.pi * t / n)
    q = 0.4
    lam = np.sort(c)[int(q * n)]
    num = np.clip(c - lam, 0, None).mean()
    assert num / (c.mean() - c.min()) == pytest.approx(float(isg.kept_sine(q)), abs=2e-3)


def test_no_headroom_raises():
    with pytest.raises(ValueError):
        isg.water_level(_signal(days=1), 0.5, 1.0)
