import numpy as np
import pytest

from carbonshift import ordinal as O
from carbonshift import provenance as pv
from carbonshift.waterfill import saving_waterfill

DAYS = 60
T = np.arange(24 * DAYS)


def _signal(seed=1, day_noise=60.0):
    r = np.random.default_rng(seed)
    level = np.repeat(r.normal(0, day_noise, DAYS), 24)  # day-to-day weather
    return 400 + level - 80 * np.cos(2 * np.pi * (T % 24) / 24) + r.normal(0, 15, T.size)


@pytest.mark.parametrize("cap", [1.2, 1.42, np.inf])
@pytest.mark.parametrize("slack", [6, 24, 48])
def test_ordinal_invariance_any_slack_and_cap(cap, slack):
    c = _signal()
    best = O.saving_of_cost(c, c, 0.5, cap, slack)
    for f in (np.log(c), c ** 3, np.exp(c / 100), np.argsort(np.argsort(c)).astype(float)):
        assert O.saving_of_cost(c, f, 0.5, cap, slack) == pytest.approx(best, rel=1e-7)


def test_non_monotone_code_loses_and_day_rank_ceiling_is_block_optimum():
    c = _signal()
    full = O.tiebroken(O.code_dayrank_full(c))
    k = O.kept(c, full, 0.5, 1.42)
    ceiling = saving_waterfill(c, 0.5, 1.42) / O.saving_of_cost(c, c, 0.5, 1.42)
    assert k < 0.97
    assert k == pytest.approx(ceiling, abs=0.03)


def test_absolute_bands_converge_with_bits():
    c = _signal()
    ks = [O.kept(c, O.tiebroken(O.code_absolute(c, b)), 0.5, 1.42) for b in (1, 3, 6)]
    assert ks[0] < ks[1] < ks[2]
    assert ks[2] > 0.99


@pytest.mark.parametrize("code", list(O.CODES))
def test_code_levels_in_range(code):
    c = _signal()
    lv = O.CODES[code](c, 2)
    assert lv.shape == c.shape
    assert lv.min() >= 0 and lv.max() <= 3
    assert np.allclose(lv, np.round(lv))


def test_tiebreak_keeps_level_order():
    lv = np.array([2.0, 0, 1, 1, 0, 2])
    for tb in ("random", "earliest"):
        cost = O.tiebroken(lv, tb)
        assert np.all(np.argsort(cost, kind="stable")[:2] < 6)
        assert np.all(np.floor(cost) == lv)


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_closed_form_matches_monte_carlo(bits):
    c = _signal(seed=3)[: 24 * 20]
    exp_s, opt_s = O.expected_loss_dayrank(c, 0.5, 1.2, bits)
    assert opt_s == pytest.approx(saving_waterfill(c, 0.5, 1.2), rel=1e-9)
    mc = np.mean([pv.saving_of(c, pv.waterfill_schedule(O.tiebroken(O.code_dayrank(c, bits), seed=s), 0.5, 1.2), 0.5)
                  for s in range(400)])
    assert mc == pytest.approx(exp_s, rel=0.01)


@pytest.mark.parametrize("bits", [1, 2, 3])
@pytest.mark.parametrize("h", [0.1, 0.3, 1.0])
def test_linear_loss_law_exact(bits, h):
    # a day that is linear in rank (slope 1 g per rank-hour), hours shuffled
    r = np.random.default_rng(0)
    c = np.concatenate([r.permutation(24).astype(float) for _ in range(5)])
    exp_s, opt_s = O.expected_loss_dayrank(c, 0.5, 1 + h, bits)
    rate, k, m = 0.5 + h, 12 / (0.5 + h), 24 // 2 ** bits
    j = k - np.floor(k / m) * m
    # continuous-rank version of rate * g * j (m - j) / 2, corrected for the fractional last hour
    jf, part = np.floor(j), j - np.floor(j)
    best = jf * (jf - 1) / 2 + part * jf
    coded = j * (m - 1) / 2
    assert (opt_s - exp_s) * 24 == pytest.approx(rate * (coded - best), rel=1e-9)


def test_linear_law_average_is_m_squared_over_12():
    m = 6
    js = np.linspace(0, m, 100001)
    assert np.mean(js * (m - js) / 2) == pytest.approx(m ** 2 / 12, rel=1e-4)
    assert O.linear_loss_law(1.0, 0.5, 1.5, 2) == pytest.approx(1.0 * 36 / 12)


def test_spearman_within_day():
    c = _signal()
    assert O.spearman_within_day(c, 3 * c + 1) == pytest.approx(1.0)
    assert O.spearman_within_day(c, -c) == pytest.approx(-1.0)
