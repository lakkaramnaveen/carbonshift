import numpy as np
import pytest

from carbonshift import tzfair as tz


def _signal(days=20, seed=0, trough_utc=20):
    rng = np.random.default_rng(seed)
    h = np.arange(24 * days)
    return 300 + 100 * np.cos(2 * np.pi * (h - trough_utc - 12) / 24) + rng.normal(0, 15, len(h))


def test_office_arrivals_local_hours():
    a = tz.office_arrivals(48, user_offset=-8)
    assert a.sum() == 16
    assert a[17] == 1 and a[16] == 0 and a[1] == 0 and a[0] == 1   # 09-17 local = 17-01 UTC


def test_choice_mu_zero_is_window_argmin_and_large_mu_runs_now():
    c = _signal()
    win = tz.windows(c, 24)
    assert np.array_equal(tz.choice(win, 0.0), np.argmin(win, axis=1))
    assert np.all(tz.choice(win, np.ptp(c) + 1) == 0)


@pytest.mark.parametrize("delta", [-6, 0, 7])
@pytest.mark.parametrize("frac", [1.0, 0.6, 0.2])
def test_lagrangian_matches_explicit_lp(delta, frac):
    c = _signal(days=10, seed=3)
    win = tz.windows(c, 24)[: 24 * 8]
    a = tz.office_arrivals(win.shape[0], delta)
    d0 = tz.group_stats(win, a).delay
    lag = tz.capped_group(win, a, frac * d0)
    lp = tz.lp_group(win, a, frac * d0)
    assert lag.saving == pytest.approx(lp.saving, abs=1e-6)
    assert lag.delay <= frac * d0 + 1e-6


def test_uncapped_lp_matches_greedy():
    c = _signal(days=6, seed=5)
    win = tz.windows(c, 24)[: 24 * 4]
    a = tz.office_arrivals(win.shape[0], 2)
    g = tz.group_stats(win, a)
    assert g.saving == pytest.approx(tz.lp_group(win, a, None).saving, abs=1e-9)


def test_time_zone_incidence_on_clock_grid():
    # trough at 20 UTC; the group whose office hours contain 20 UTC saves least
    c = _signal(days=30, seed=1, trough_utc=20)
    r = tz.zone(c, region_offset=0)
    worst = r.deltas[np.argmin(r.saving_opt)]
    local_hours = (20 + worst) % 24
    assert 9 <= local_hours < 17
    assert r.saving_opt.max() / r.saving_opt.min() > 3
    assert 0 <= r.price_of_fairness < 0.2
    assert np.all(r.delay_fair <= r.dbar + 1e-6)


def test_clock_saving_tracks_schedule():
    c = _signal(days=30, seed=2)
    r = tz.zone(c, 0)
    cs = tz.clock_saving(c, 0)
    assert np.corrcoef(cs, r.saving_opt)[0, 1] > 0.95


def test_priced_fleet_keeps_target():
    c = _signal(days=15, seed=4)
    mu, d, s = tz.priced_fleet(c, 0, 0.9)
    r = tz.zone(c, 0)
    assert s.sum() >= 0.9 * r.saving_opt.sum() - 1e-9
    assert d.mean() < r.delay_opt.mean()
