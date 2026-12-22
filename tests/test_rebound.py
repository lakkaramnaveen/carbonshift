import numpy as np
import pytest

from carbonshift import rebound as rb
from carbonshift.internal_signal import facility_emissions


def _signal(days=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    return 300 + 100 * np.cos(2 * np.pi * (t % 24 - 13) / 24) + rng.normal(0, 10, t.size)


def test_induced_growth():
    assert rb.induced_growth(0.0, 0.5) == 0.0
    assert rb.induced_growth(1.0, 0.5) == pytest.approx(1.0)
    assert rb.induced_growth(1.0, 0.25) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        rb.induced_growth(1.0, 1.0)


def test_zero_elasticity_reproduces_claim():
    ci = _signal()
    o = rb.offer(ci, 0.5, 0.5, 0.0, cap=1.42)
    assert o.after == pytest.approx(o.claimed)
    assert o.rebound == pytest.approx(0.0)
    assert o.net_change == pytest.approx(-o.claimed_saving)


def test_closed_form_matches_bisection():
    ci = _signal()
    for cap, mode in ((None, "uncapped"), (1.42, "scaled")):
        o = rb.offer(ci, 0.5, 0.5, 0.0, cap=cap, cap_mode=mode)
        closed = rb.breakeven_eta_closed(o.claimed_saving, 0.5, 0.5)
        num = rb.breakeven_eta(ci, 0.5, 0.5, cap=cap, cap_mode=mode)
        assert num == pytest.approx(closed, rel=1e-5)
        # at eta* the offer is carbon neutral: rebound = 1
        assert rb.offer(ci, 0.5, 0.5, closed, cap, mode).rebound == pytest.approx(1.0, abs=1e-6)


def test_fixed_cap_eats_headroom():
    ci = _signal()
    scaled = rb.offer(ci, 0.5, 0.5, 1.0, cap=1.42, cap_mode="scaled")
    fixed = rb.offer(ci, 0.5, 0.5, 1.0, cap=1.42, cap_mode="fixed")
    assert fixed.after >= scaled.after - 1e-9  # less headroom per unit can only hurt
    with pytest.raises(ValueError):
        rb.offer(ci, 0.5, 0.5, 3.0, cap=1.42, cap_mode="fixed")  # 2.37x demand > cap


def test_batch_model_induced_work_at_marginal_intensity():
    ci = _signal()
    eps = 1e-4
    o = rb.offer(ci, 0.5, 0.5, 0.0, demand="batch")
    o2 = rb.offer(ci, 0.5, 0.5, eps / np.log(2), demand="batch")  # phi grows by ~0.5*eps
    added = (o2.after - o.after) / (0.5 * eps * len(ci))
    assert added == pytest.approx(rb.marginal_intensity_of_flex(ci, 0.5), rel=1e-3)


def test_neutral_discount_and_surcharge():
    s = 0.07
    d = rb.carbon_neutral_discount(s, 0.5, 1.0)
    assert d == pytest.approx(2 * 0.07)  # eta = 1: 1 - (1 - s) = s
    assert rb.breakeven_eta_closed(s, 0.5, d) == pytest.approx(1.0)
    assert rb.revenue_neutral_surcharge(0.5, 0.5) == pytest.approx(0.5)
    assert rb.carbon_neutral_discount(s, 0.5, 0.0) == 1.0


def test_flat_signal_backfires_immediately():
    ci = np.full(24 * 5, 400.0)
    assert rb.breakeven_eta(ci, 0.5, 0.5) == 0.0


def test_homogeneity_used_by_closed_form():
    ci = _signal()
    assert 2.0 * facility_emissions(ci, 0.5, 1.42) == pytest.approx(
        rb.shifted_emissions(ci, 0.5, 2.0, 1.42, "scaled"))
