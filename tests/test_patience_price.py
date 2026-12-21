import numpy as np
import pytest

from carbonshift.patience_price import (
    carbon_fill, human_clock, price_wedge, slack_value_g_per_kwh, spend, valley_fill,
)


def test_human_clock_mean_and_ratio():
    h = np.arange(24)
    c = human_clock(h, offset=0, peak_local=15, trough_over_peak=0.5)
    assert c.mean() == pytest.approx(1.0)
    assert c.argmax() == 15
    assert c.min() / c.max() == pytest.approx(0.5)
    # offset shifts the peak in UTC
    assert human_clock(h, offset=3, peak_local=15).argmax() == 12


def test_valley_fill_flattens_and_conserves():
    base = np.array([[1.0, 2.0, 3.0, 0.5]])
    y = valley_fill(base, np.array([2.0]))
    assert y.sum() == pytest.approx(2.0)
    tot = base + y
    filled = y[0] > 1e-9
    assert np.allclose(tot[0, filled], tot[0, filled][0])
    assert y[0, 2] == pytest.approx(0.0)


def test_carbon_fill_is_lp_optimum():
    from scipy.optimize import linprog
    rng = np.random.default_rng(0)
    ci = rng.uniform(50, 500, (1, 24))
    base = rng.uniform(0.2, 0.8, (1, 24))
    cap, E = 1.3, 6.0
    y = carbon_fill(ci, base, np.array([E]), cap)
    res = linprog(ci[0], A_eq=np.ones((1, 24)), b_eq=[E], bounds=list(zip(np.zeros(24), cap - base[0])))
    assert (ci * y).sum() == pytest.approx(res.fun, rel=1e-9)
    assert np.all(base + y <= cap + 1e-12)


def test_spend_flat_clock_and_signs():
    L = 24 * 30
    hours = np.arange(L) % 24
    # solar-like grid: clean at local noon; human clock peaks at 15 local
    ci = 300 - 200 * np.exp(-((hours - 12) / 3.0) ** 2)
    clock = human_clock(hours, offset=0)
    r = spend(ci, clock, phi=0.5)
    assert r.carbon_saving > 0
    assert r.capacity_saving < 0          # valley filling into the night raises emissions
    assert r.rho < 0
    assert r.valley_peak < r.blind_peak
    # evening-clean grid (clean at night): valley filling helps
    ci2 = 300 - 200 * np.exp(-((hours - 3) / 3.0) ** 2)
    r2 = spend(ci2, clock, phi=0.5)
    assert r2.capacity_saving > 0 and r2.rho > 0
    # a flat human clock: blind = flat, valley fill = blind (no valleys)
    r3 = spend(ci, np.ones(L), phi=0.5)
    assert r3.capacity_saving == pytest.approx(0.0, abs=1e-9)


def test_carbon_optimum_dominates_valley_fill():
    rng = np.random.default_rng(1)
    L = 24 * 60
    ci = rng.uniform(100, 600, L)
    clock = human_clock(np.arange(L) % 24, offset=2)
    r = spend(ci, clock, phi=0.3, offset=2)
    assert r.carbon_g <= r.capacity_g + 1e-9
    assert r.carbon_g <= r.blind_g + 1e-9


def test_slack_value_and_wedge():
    ci = np.tile(np.r_[np.full(12, 100.0), np.full(12, 300.0)], 10)
    assert slack_value_g_per_kwh(ci) == pytest.approx(100.0)
    w = price_wedge(100.0, price_per_kwh=2.0, discount=0.5, scc=200.0)
    assert w.carbon_value_usd_per_kwh == pytest.approx(0.02)
    assert w.wedge == pytest.approx(50.0)
    assert w.breakeven_usd_per_t == pytest.approx(10_000.0)
    assert w.carbon_funded_discount == pytest.approx(0.01)
