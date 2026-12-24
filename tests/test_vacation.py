import numpy as np
import pytest

from carbonshift import vacation as v


def test_spells_circular():
    r = np.array([0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)   # wrap: last 0 joins first 0
    assert sorted(v.dirty_spells(r).tolist()) == [2, 3]


def test_renewal_identity_equals_direct_count():
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = rng.random(500) < rng.uniform(0.05, 0.6)
        r[0] = True
        w = v.wait_times(r)
        assert np.mean(w) == pytest.approx(v.mean_wait_renewal(v.dirty_spells(r), r.size))


def test_clock_wait():
    r = np.tile(np.r_[np.ones(6), np.zeros(18)].astype(bool), 30)
    assert v.rule_policy(np.arange(r.size, dtype=float) % 7 + 1, r).mean_wait == pytest.approx(v.clock_mean_wait(0.25))
    assert v.clock_mean_wait(0.25) == pytest.approx(18 * 19 / 48)


def test_inspection_paradox_same_share_longer_wait():
    # same share of runnable hours (1/4), one long spell vs many short ones
    clock = np.tile(np.r_[np.ones(6), np.zeros(18)].astype(bool), 28)
    lump = np.r_[np.ones(168), np.zeros(504)].astype(bool)
    assert clock.mean() == lump.mean()
    assert v.mean_wait_renewal(v.dirty_spells(lump), lump.size) > 20 * v.mean_wait_renewal(v.dirty_spells(clock), clock.size)
    assert v.tail_share(v.dirty_spells(lump)) == 1.0


def test_continuous_mc_matches_closed_form():
    rng = np.random.default_rng(2)
    r = rng.random(2000) < 0.3
    mc = v.continuous_mean_wait_mc(r, n=400_000, seed=3)
    assert mc == pytest.approx(v.continuous_mean_wait(v.dirty_spells(r), r.size), rel=0.02)


def test_deadline_bounds_wait_and_d1_is_run_now():
    ci = np.random.default_rng(4).uniform(100, 500, 24 * 20)
    r1 = v.deadline_policy(ci, 1)
    assert r1.mean_wait == 0 and r1.saving == pytest.approx(0.0)
    r = v.deadline_policy(ci, 12)
    assert r.max_wait <= 11 and r.saving > 0
    W, S = v.deadline_curve(ci, [1, 4, 12])
    assert np.all(np.diff(S) >= -1e-12)


def test_timeout_caps_wait():
    ci = np.r_[np.full(100, 500.0), np.full(20, 100.0)]
    r = v.threshold_runnable(ci, 0.1)
    assert v.rule_policy(ci, r, timeout=24).max_wait == 24


def test_persistence_forecast_is_yesterday():
    idx = v.persistence_forecast_index(100, 30)
    assert idx[50, 0] == 26 and idx[50, 23] == 49 and idx[50, 24] == 26


def test_deadline_forecast_perfect_on_periodic_signal():
    day = np.r_[np.full(10, 400.0), np.full(4, 100.0), np.full(10, 400.0)]
    ci = np.tile(day, 30)
    a = v.deadline_policy(ci, 24)
    b = v.deadline_policy_forecast(ci, 24)
    assert b.saving == pytest.approx(a.saving)


def test_rolling_threshold_share():
    ci = np.random.default_rng(5).uniform(0, 1, 5000)
    assert v.rolling_threshold_runnable(ci, 0.25).mean() == pytest.approx(0.25, abs=0.03)


def test_scale_invariance():
    ci = np.random.default_rng(6).uniform(100, 500, 24 * 30)
    a = v.rule_policy(ci, v.threshold_runnable(ci, 0.2))
    b = v.rule_policy(3 * ci + 50, v.threshold_runnable(3 * ci + 50, 0.2))
    assert a.mean_wait == b.mean_wait
