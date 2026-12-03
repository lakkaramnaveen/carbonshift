import numpy as np
import pytest

from carbonshift import herding as H
from carbonshift.curtailment import fleet_emissions, herd_profile
from carbonshift.ordinal import code_absolute

DAYS = 40
T = np.arange(24 * DAYS)


def _signal(seed=3):
    r = np.random.default_rng(seed)
    return 300 + np.repeat(r.normal(0, 40, DAYS), 24) - 90 * np.cos(2 * np.pi * (T % 24) / 24) + r.normal(0, 10, T.size)


def test_meanfield_precise_equals_herd():
    c = _signal()
    mf = H.coarse_herd_profile(c, None, 0.5, 24)
    assert np.allclose(mf, herd_profile(c, 0.5, np.inf, 24))


def test_meanfield_conserves_work_and_respects_windows():
    c = _signal()
    lev = code_absolute(c, 2)
    a = 0.5 * np.ones(len(c))
    y = H.meanfield_profile(lev, a, 24)
    assert y.sum() == pytest.approx(a.sum())
    # cumulative service never exceeds cumulative arrivals (no work served before it arrives)
    assert np.all(np.cumsum(y) <= np.cumsum(a) + 1e-9)


def test_meanfield_is_limit_of_sampled_fleets():
    c = _signal()
    lev = code_absolute(c, 2)
    mf = (1 - 0.5) + H.meanfield_profile(lev, 0.5 * np.ones(len(c)), 24)
    err = [np.abs(H.sampled_profile(lev, 0.5, np.inf, 24, n) - mf).mean() for n in (4, 64)]
    assert err[1] < err[0] / 2.5  # ~1/sqrt(n)


def test_coarse_code_spreads_the_herd_and_peak_bound_holds():
    c = _signal()
    pre = H.coarse_herd_profile(c, None, 0.5, 24)
    two = H.coarse_herd_profile(c, 2, 0.5, 24)
    assert np.quantile(two, 0.99) < 0.5 * np.quantile(pre, 0.99)
    assert two.max() <= H.peak_bound(code_absolute(c, 2), 0.5, 24) + 1e-9
    assert pre.max() <= H.peak_bound(c, 0.5, 24) + 1e-9


def test_coarse_code_beats_precise_against_finite_free_supply():
    # free supply in the 6 cleanest hours of each day, a large fleet: precise herd overflows, the 2-bit code does not
    c = _signal()
    hour = T % 24
    C = np.where((hour <= 2) | (hour >= 21), 1.2, 0.0)  # per-unit curtailment around the daily minimum
    m = np.full(len(c), 490.0)
    base = fleet_emissions(np.ones(len(c)), C, m)
    pre = base - fleet_emissions(H.coarse_herd_profile(c, None, 0.5, 24), C, m)
    two = base - fleet_emissions(H.coarse_herd_profile(c, 2, 0.5, 24), C, m)
    assert two > pre
