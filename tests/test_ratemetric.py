import numpy as np
import pytest

from carbonshift import ratemetric as rm

T = np.arange(24 * 40)
SINE = 400.0 - 120.0 * np.cos(2 * np.pi * T / 24)
RNG = np.random.default_rng(7)
NOISY = SINE + RNG.normal(0, 40, SINE.size).clip(-300, 300)


@pytest.mark.parametrize("p0,e", [(0.0, 0.0), (0.257, 0.0), (0.0, 45.7), (0.257, 45.7)])
def test_threshold_three_ways(p0, e):
    """Bisection on Dinkelbach's F, the closed-form water level and an exhaustive scan agree (phi = 0)."""
    lam, _ = rm.sci_optimal(NOISY, 0.0, 0.42, p0, e)
    assert lam == pytest.approx(rm.threshold_closed_form(NOISY, 0.42, p0, e), abs=1e-6)
    assert lam == pytest.approx(rm.sci_bruteforce(NOISY, 0.42, p0, e), abs=1e-6)


@pytest.mark.parametrize("p0,e", [(0.0, 0.0), (0.257, 45.7)])
def test_dinkelbach_matches_lp(p0, e):
    short = NOISY[: 24 * 10]
    lam, _ = rm.sci_optimal(short, 0.5, 0.42, p0, e)
    assert lam == pytest.approx(rm.sci_lp(short, 0.5, 0.42, p0, e), rel=1e-7)


def test_marginal_equals_average_rule():
    """Every hour with (1 - p0) c_t below the achieved SCI runs at capacity; none above carries filler."""
    lam, L = rm.sci_optimal(NOISY, 0.0, 0.42)
    days = NOISY.reshape(-1, 24)
    assert np.all(L[days < lam - 1e-6] == pytest.approx(1.42))
    assert np.all(L[days > lam + 1e-6] == pytest.approx(1.0))
    o = rm.evaluate(days, L, 0.42, 0.0, 0.0)
    assert o.sci == pytest.approx(lam, rel=1e-8)


def test_rate_optimum_never_emits_less_than_emission_optimum():
    for p0, e in [(0.0, 0.0), (0.257, 45.7)]:
        r = rm.compare(NOISY, 0.5, 0.42, p0, e)
        assert r["sci_E"] >= r["shift_E"] - 1e-9
        assert r["sci_sci"] <= r["shift_sci"] + 1e-9
        f = rm.compare(NOISY, 0.0, 0.42, p0, e)
        assert f["sci_dE_pct"] > 0  # induced filler always adds emissions on a varying grid


def test_flat_signal_no_filler():
    for level in (300.0, 523.7, 61.13):  # ties are indifferent and must not be filled
        flat = np.full(24 * 5, level)
        r = rm.compare(flat, 0.0, 0.42)
        assert r["work_gain_pct"] == pytest.approx(0.0)
        assert r["sci_dE_pct"] == pytest.approx(0.0)


def test_carbon_blind_condition():
    """With idle power and embodied carbon the optimum fills every hour iff (1-p0) max c < cbar + e."""
    p0, e = 0.257, 45.7
    for ci in (SINE, NOISY, 3 * SINE - 800):
        ci = np.clip(ci, 1.0, None)
        _, L = rm.sci_optimal(ci, 0.0, 0.42, p0, e)
        full = bool(np.all(L > 1.42 - 1e-9))
        assert full == bool((1 - p0) * ci.max() < ci.mean() + e)


def test_embodied_raises_threshold():
    lams = [rm.sci_optimal(NOISY, 0.0, 0.42, 0.0, e)[0] for e in (0.0, 20.0, 60.0)]
    assert lams[0] < lams[1] < lams[2]


def test_shift_load_is_waterfill():
    days = SINE.reshape(-1, 24)
    L = rm.shift_load(days, 0.5, 0.42)
    assert L.sum(axis=1) == pytest.approx(24.0)
    assert L.max() <= 1.42 + 1e-12 and L.min() >= 0.5 - 1e-12
