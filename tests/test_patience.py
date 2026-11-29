import numpy as np
import pytest

from carbonshift import patience as P
from carbonshift.facility import capped_shift


def sine(days=40, amp=100.0, phase=0.5):
    t = np.arange(24 * days)
    return 300 - amp * np.cos(2 * np.pi * (t + phase) / 24)


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(3)
    return sine(30) + rng.normal(0, 25, 24 * 30)


def test_little_equals_fifo_cohorts(noisy):
    a = np.full(len(noisy), 0.5)
    for cap in (1.2, 1.42, np.inf):
        r = P.schedule(noisy, 0.5, cap, 24)
        assert r.delay_h == pytest.approx(P.fifo_delay(a, r.served), abs=1e-6)


def test_abel_summation_equals_lp_saving(noisy):
    a = np.full(len(noisy), 0.5)
    for cap in (1.2, 1.42):
        r = P.schedule(noisy, 0.5, cap, 24)
        c = capped_shift(noisy, 0.5, cap, 24)
        assert r.saving == pytest.approx(c.baseline_g - c.optimised_g, rel=1e-5)
        assert P.abel_saving(noisy, a, r.served) == pytest.approx(r.saving, abs=1e-6)
        assert r.saving <= P.descent_bound(noisy, a, r.served) + 1e-9


def test_min_delay_never_more_delay(noisy):
    for cap in (1.2, 1.42):
        d0 = P.schedule(noisy, 0.5, cap, 24, min_delay=False)
        d1 = P.schedule(noisy, 0.5, cap, 24, min_delay=True)
        assert d1.delay_h <= d0.delay_h + 1e-6
        assert d1.saving == pytest.approx(d0.saving, rel=1e-5)


@pytest.mark.parametrize("h", [0.2, 0.5, 1.0])
def test_sine_closed_form(h):
    ci = sine(60)
    q = 0.5 / (0.5 + h)
    r = P.schedule(ci, 0.5, 1 + h, 24)
    assert r.delay_h == pytest.approx(float(P.sine_delay(q)), abs=0.5)  # hourly sampling
    assert r.price == pytest.approx(float(P.sine_price(100, q)), rel=0.1)


def test_sine_price_band():
    q = np.linspace(1e-4, 1 - 1e-4, 999)
    p = P.sine_price(1.0, q)
    assert p.min() == pytest.approx(1 / 12, rel=1e-3)
    assert p.max() == pytest.approx(1 / (3 * np.pi), rel=1e-4)
    assert q[p.argmax()] == pytest.approx(0.5, abs=2e-3)


def test_waiting_cost_is_tilted_signal(noisy):
    o1, o2 = P.tilted_equivalence(noisy, 0.5, 1.42, w=2.0)
    assert o1 == pytest.approx(o2, rel=1e-7)


def test_frontier_monotone(noisy):
    f = P.frontier(noisy, 0.5, 1.42, ws=(0, 0.5, 2, 8, 64))
    s = [x[1] for x in f]
    d = [x[2] for x in f]
    assert all(np.diff(s) <= 1e-6) and all(np.diff(d) <= 1e-6)
    assert d[-1] < 0.05 * d[0]  # a waiting cost above any hourly drop stops all waiting


def test_flat_signal_no_wait():
    r = P.schedule(np.full(24 * 10, 300.0), 0.5, 1.42, 24)
    assert r.saving == pytest.approx(0, abs=1e-9)
    assert r.delay_h == pytest.approx(0, abs=1e-6)  # ties broken by least delay


def test_fifo_rejects_service_before_arrival():
    with pytest.raises(ValueError):
        P.fifo_delay(np.array([0.0, 1.0]), np.array([1.0, 0.0]))


def test_iid_signal_waits_half_the_slack():
    # for an exchangeable signal the minimum is uniform in the window: E[delay] = s/2 exactly
    rng = np.random.default_rng(7)
    ci = rng.normal(300, 50, 24 * 365)
    for slack in (6, 24):
        assert P.schedule(ci, 0.5, np.inf, slack).delay_h == pytest.approx(slack / 2, rel=0.03)
    assert P.schedule(ci, 0.5, 1.42, 24).delay_h == pytest.approx(12, rel=0.06)
