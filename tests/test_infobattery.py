import numpy as np
import pytest

from carbonshift import infobattery as ib


def _series(days=60, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(days * 24)
    return 400 * (1 + amp * np.cos(2 * np.pi * (h - 13) / 24)) + rng.normal(0, 5, len(h))


def test_flat_signal_needs_perfect_hit_rate():
    b = ib.breakeven(np.full(24 * 30, 300.0))
    assert b.ratio == pytest.approx(1.0)
    assert b.p_star == pytest.approx(1.0)
    assert ib.speculative_change(0.9, b.ratio) == pytest.approx(1 / 0.9 - 1)


def test_sinusoid_oracle_ratio_and_rules_order():
    ci = _series(amp=0.3)
    o = ib.breakeven(ci, rule="oracle")
    p = ib.breakeven(ci, rule="persistence")
    assert o.ratio == pytest.approx(0.7, abs=0.03)       # min of 1 + 0.3 cos is 0.7
    assert o.ratio <= p.ratio < 1.0
    assert ib.breakeven(ci, k=0.5).p_star == pytest.approx(0.5 * o.ratio)


def test_simulation_matches_closed_form():
    ci = _series(days=90)
    w = ib.need_clock("human")
    closed = ib.breakeven(ci, offset=0, clock=w, rule="persistence").ratio
    sim = ib.simulate_breakeven(ci, 0, w, "persistence", n_items=2000)
    assert sim == pytest.approx(closed, rel=0.01)


def test_newsvendor_quantile_and_monte_carlo():
    r, cv = 0.8, 0.5
    q = ib.optimal_stock(r, 1.0, cv)
    qs = np.linspace(0.05, 2.0, 80)
    sim = ib.simulate_newsvendor(r, cv, qs)
    assert qs[sim.argmin()] == pytest.approx(q, abs=0.05)
    closed = ib.emissions(qs, r, 1.0, cv)
    assert np.max(np.abs(closed - sim)) < 0.01
    nv = ib.newsvendor(r, cv)
    assert nv.saving_opt >= nv.saving_at_mean
    assert nv.saving_opt <= nv.saving_perfect + 1e-12


def test_backfire_cv():
    r = 0.84
    v = ib.backfire_cv(r)
    assert ib.emissions(1.0, r, 1.0, v) == pytest.approx(1.0, abs=1e-6)
    assert v == pytest.approx(ib.backfire_cv_normal(r), rel=0.25)
    assert ib.optimal_stock(1.2, 1.0, 0.3) == 0.0
