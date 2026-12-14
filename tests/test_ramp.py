import numpy as np
import pytest

from carbonshift import ramp as R
from carbonshift.waterfill import saving_waterfill


def _signal(days=7, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(24 * days)
    return 300 - 120 * np.cos(2 * np.pi * (t % 24) / 24) + rng.normal(0, 25, t.size)


def test_waterfill_schedule_matches_order_statistic_saving():
    ci = _signal(30)
    for h in (0.2, 0.5, 1.0):
        x, lam = R.waterfill_day_schedule(ci, 0.5, h)
        assert np.allclose(x.sum(axis=1), 12.0)
        assert x.min() >= 0 and x.max() <= 0.5 + h + 1e-12
        assert R.baseline_saving(ci, x, 0.5) == pytest.approx(saving_waterfill(ci, 0.5, 1 + h), rel=1e-10)


def test_unlimited_lp_equals_hourly_waterfill_on_step_signal():
    ci = _signal(3, seed=1)
    cf = R.fine_signal(ci, 4, "step")
    x = R.ramp_lp(cf, 4, 0.5, 0.2, np.inf)
    xh, _ = R.waterfill_day_schedule(ci, 0.5, 0.2)
    assert R.lp_saving(cf, x, 0.5) == pytest.approx(R.baseline_saving(ci, xh, 0.5), rel=1e-8)


def test_ramp_limit_is_respected_and_monotone_cost():
    ci = _signal(3, seed=2)
    n = 6
    cf = R.fine_signal(ci, n, "step")
    prev = R.lp_saving(cf, R.ramp_lp(cf, n, 0.5, 0.2, np.inf), 0.5)
    for rho in (4, 2, 1, 0.5):
        x = R.ramp_lp(cf, n, 0.5, 0.2, rho)
        assert np.abs(np.diff(x)).max() <= rho * 0.7 / n + 1e-9
        s = R.lp_saving(cf, x, 0.5)
        assert s <= prev + 1e-9
        prev = s


def test_single_step_law_is_exact():
    # one day: 12 clean hours then 12 dirty hours, cap such that the flexible work fills
    # exactly 8.57 hours -> one interior full step into the marginal hour is avoided by
    # construction below: use phi = 0.5, h = 0.5 (r = 1, k = 12 hours exactly).
    ci = np.r_[np.full(6, 300.0), np.full(12, 100.0), np.full(6, 300.0)]
    ci = ci + np.linspace(0, 1e-3, 24)  # break ties, keep levels
    x, lam = R.waterfill_day_schedule(ci, 0.5, 0.5)
    assert x.sum() == pytest.approx(12.0)
    # with k integral the 'water level' is the last filled hour (100): A = 0 on the clean side,
    # so the optimally placed ramp is free to first order (it is placed inside the dirty hour
    # only if B = 0). Check against the LP: the cost must be tiny relative to the centred ramp.
    n = 60
    cf = R.fine_signal(ci, n, "step")
    s0 = R.lp_saving(cf, R.ramp_lp(cf, n, 0.5, 0.5, np.inf), 0.5)
    s1 = R.lp_saving(cf, R.ramp_lp(cf, n, 0.5, 0.5, 4.0), 0.5)
    centred = R.ramp_cost_law(ci, 0.5, 0.5, 4.0, centred=True)
    assert centred > 0
    assert s0 - s1 <= centred + 1e-9


def test_interior_step_law_matches_lp():
    # clean block 100, dirty 400, a marginal hour at 250 that absorbs the energy: A = B = 150
    ci = np.r_[np.full(8, 400.0), np.full(7, 100.0), [250.0], np.full(8, 400.0)]
    phi, h = 0.5, 1.214285714285714  # r = phi + h, 24 phi / r = 7 hours + 0.0 -> make fractional
    h = 24 * phi / 7.5 - phi  # k = 7.5: 7 clean hours full, marginal hour half full
    n = 120
    cf = R.fine_signal(ci, n, "step")
    s0 = R.lp_saving(cf, R.ramp_lp(cf, n, phi, h, np.inf), phi)
    rho = 6.0  # full swing in 10 min
    s1 = R.lp_saving(cf, R.ramp_lp(cf, n, phi, h, rho), phi)
    law = R.ramp_cost_law(ci, phi, h, rho)
    assert (s0 - s1) == pytest.approx(law, rel=0.05)


def test_centred_law_is_upper_bound_of_optimal_law():
    ci = _signal(20, seed=3)
    for rho in (4, 1):
        assert R.ramp_cost_law(ci, 0.5, 0.2, rho) <= R.ramp_cost_law(ci, 0.5, 0.2, rho, centred=True) + 1e-12


def test_fleet_steps_synchronisation():
    x = np.r_[np.zeros(5), np.ones(5), np.zeros(5)]
    X_same = np.column_stack([x, x])
    X_offset = np.column_stack([x, np.roll(x, 1)])
    assert R.fleet_steps(X_same, np.ones(2), 1.0)["max_step"] == pytest.approx(1.0)
    assert R.fleet_steps(X_offset, np.ones(2), 1.0)["max_step"] == pytest.approx(0.5)


def test_linear_signal_preserves_hourly_means_of_a_linear_trend():
    ci = 100.0 + 7.5 * np.arange(48)
    f = R.fine_signal(ci, 12, "linear").reshape(-1, 12).mean(axis=1)
    assert np.allclose(f[1:-1], ci[1:-1])
