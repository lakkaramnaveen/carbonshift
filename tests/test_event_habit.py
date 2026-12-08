import numpy as np
import pytest
from scipy.optimize import linprog

from carbonshift import event_habit as E
from carbonshift.waterfill import saving_waterfill


def _sine(days=30, amps=None, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    amps = rng.uniform(20, 120, days) if amps is None else np.asarray(amps, float)
    return np.concatenate([300 - a * np.cos(2 * np.pi * t / 24) + rng.normal(0, 1, 24) for a in amps])


@pytest.mark.parametrize("cap", [1.2, 1.5, np.inf])
def test_daily_savings_match_waterfill_and_draw(cap):
    ci = _sine()
    s = E.daily_savings(ci, 0.5, cap)
    assert s.mean() == pytest.approx(saving_waterfill(ci, 0.5, cap), rel=1e-12)
    assert E.saving(ci, E.carbon_draw(ci, 0.5, cap)) == pytest.approx(s.mean(), rel=1e-9)


def test_carbon_draw_conserves_work_and_respects_cap():
    ci = _sine()
    d = E.carbon_draw(ci, 0.5, 1.2)
    assert E._days(d).sum(axis=1) == pytest.approx(np.full(30, 24.0))
    assert d.max() <= 1.2 + 1e-12 and d.min() >= 0.5 - 1e-12


def test_concentration_even_and_concentrated():
    even = E.concentration(np.ones(100))
    assert even["gini"] == pytest.approx(0.0, abs=1e-12)
    assert even["top20pct"] == pytest.approx(0.2)
    assert even["days_for_half"] == pytest.approx(0.5)
    one = np.zeros(100)
    one[3] = 1
    c = E.concentration(one)
    assert c["top1pct"] == pytest.approx(1.0) and c["days_for_half"] == pytest.approx(0.01)


def test_saving_spread_follows_swing():
    # water-filling: day saving is proportional to the day's amplitude, so the Gini values agree
    amps = np.linspace(10, 200, 60)
    ci = _sine(60, amps)
    s = E.daily_savings(ci, 0.5, 1.2)
    assert E.gini(s) == pytest.approx(E.gini(amps), abs=0.02)


def test_event_mask_targets_peak_days():
    nl = np.tile(np.arange(24.0), 10)
    nl[3 * 24 + 18] = 1000  # day 3 has the highest peak, at hour 18
    m = E._days(E.event_mask(nl, 1, window=4))
    assert m.sum() == 4 and m[3, 16:20].all()
    assert not E.event_mask(nl, 0).any()


def test_event_draw_sheds_and_recovers():
    ci = _sine(5)
    nl = ci.copy()
    m = E.event_mask(nl, 2)
    d = E.event_draw(ci, m, 0.5, 1.2)
    assert E._days(d).sum(axis=1) == pytest.approx(np.full(5, 24.0))
    assert np.all(d[m] == pytest.approx(0.5))
    assert d.max() <= 1.2 + 1e-12
    # shedding the dirtiest hours and refilling clean ones saves carbon
    assert E.saving(ci, d) > 0


def test_stacked_matches_lp_and_costs_little_when_peak_is_dirty():
    ci = _sine(20)
    m = E.event_mask(ci, 5)  # windows on the dirtiest hours of the 5 highest days
    st = E.carbon_draw(ci, 0.5, 1.2, forbid=m)
    for j in np.where(E._days(m).any(axis=1))[0]:
        c, allowed = E._days(ci)[j], ~E._days(m)[j].astype(bool)
        res = linprog(c, A_eq=np.ones((1, 24)), b_eq=[12.0], bounds=[(0, 0.7 if a else 0) for a in allowed],
                      method="highs")
        assert np.dot(c, E._days(st)[j] - 0.5) == pytest.approx(res.fun, rel=1e-9)
    assert E.saving(ci, st) == pytest.approx(E.saving(ci, E.carbon_draw(ci, 0.5, 1.2)), rel=1e-9)


def test_peak_relief_and_threshold():
    draw = np.array([1.0, 0.5, 1.2, 1.0])
    nl = np.array([1.0, 9.0, 2.0, 3.0])
    assert E.peak_relief(draw, nl, 1) == pytest.approx(0.5)
    assert E.peak_relief(draw, nl, 2) == pytest.approx(0.25)
    frac, kept = E.threshold_kept(np.array([1.0, 2.0, 3.0, 4.0]), 2.5)
    assert frac == 0.5 and kept == pytest.approx(0.7)
