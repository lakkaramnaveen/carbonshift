import numpy as np
import pytest
from scipy.optimize import linprog

from carbonshift import vintage as v
from carbonshift import waterfill as wf


def _sine_days(n=10, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    return np.array([400 * (1 - amp * np.cos(2 * np.pi * (t - rng.integers(24)) / 24)) * rng.uniform(0.8, 1.2)
                     for _ in range(n)])


def test_energy_piecewise():
    f = v.fleet_two_tier(0.2, 2.0)
    assert v.energy(1.0, f) == pytest.approx(1.0)
    assert v.energy(1.1, f) == pytest.approx(1.2)
    assert v.energy(0.5, f) == pytest.approx(0.5)
    assert v.marginal_efficiency(1.05, f) == 2.0
    with pytest.raises(ValueError):
        v.energy(1.3, f)
    with pytest.raises(ValueError):
        v.energy(1.0, [(1.0, 2.0), (0.2, 1.0)])


def test_uniform_fleet_equals_waterfilling():
    C = _sine_days(30)
    for h in (0.1, 0.2, 0.5):
        f = v.fleet_uniform(h)
        s = v.emissions(C, v.schedule_flat(C), f) - v.emissions(C, v.schedule_naive(C, 0.5, h), f)
        assert s == pytest.approx(wf.saving_waterfill(C.ravel(), 0.5, 1 + h), rel=1e-10)


def test_k_one_is_lossless_battery():
    C = _sine_days(20)
    r = v.evaluate(C, 0.5, 0.2, v.fleet_two_tier(0.2, 1.0))
    assert r["kept_aware"] == pytest.approx(1.0)
    assert r["kept_naive"] == pytest.approx(1.0)
    assert r["energy_naive"] == pytest.approx(0.0, abs=1e-12)


def test_pairing_closed_form_equals_greedy():
    C = _sine_days(40, amp=0.4, seed=3)
    for h in (0.2, 0.5):
        for k in (1.1, 1.3, 1.8):
            f = v.fleet_two_tier(h, k)
            greedy = v.emissions(C, v.schedule_flat(C), f) - v.emissions(C, v.schedule_aware(C, 0.5, h, f), f)
            assert v.pairing_saving_two_tier(C, 0.5, h, k) == pytest.approx(greedy, rel=1e-9, abs=1e-12)


def test_greedy_equals_lp():
    rng = np.random.default_rng(5)
    for trial in range(6):
        c = rng.uniform(100, 800, 24)
        h = [0.2, 0.5][trial % 2]
        f = v.fleet_ladder(h, 4, 1.15)
        b = np.concatenate([[0.0], np.cumsum([s[0] for s in f])])
        e = np.array([s[1] for s in f])
        lo, cap = 0.5, 1 + h
        w = np.clip(np.minimum(b[1:], cap) - np.maximum(b[:-1], lo), 0, None)
        # variables x[t, j] in [0, w_j], sum = 12, cost c_t e_j
        cost = (c[:, None] * e[None, :]).ravel()
        res = linprog(cost, A_eq=np.ones((1, cost.size)), b_eq=[24 * 0.5],
                      bounds=[(0, wj) for _ in range(24) for wj in w], method="highs")
        base = (c * v.energy(np.full(24, lo), f)).sum()
        L = v.schedule_aware(c, 0.5, h, f)
        assert (c * v.energy(L, f)).sum() == pytest.approx(base + res.fun, rel=1e-9)


def test_naive_raises_emissions_when_gap_exceeds_swing():
    # the day's dirtiest/cleanest ratio is 1.2; an old generation 1.5x worse makes every shift a loss
    c = np.r_[np.full(12, 500.0), np.full(12, 600.0)]
    r = v.evaluate(c, 0.5, 0.2, v.fleet_two_tier(0.2, 1.5))
    assert r["saving_aware"] == pytest.approx(0.0, abs=1e-12)
    assert r["saving_naive"] < 0
    assert v.breakeven_k(c)[0] == pytest.approx(1.2)
    r2 = v.evaluate(c, 0.5, 0.2, v.fleet_two_tier(0.2, 1.1))
    assert r2["saving_aware"] > 0


def test_kkt_economic_dispatch():
    # interior hours of the vintage-aware optimum share one marginal carbon cost c_t e(L_t)
    rng = np.random.default_rng(7)
    c = rng.uniform(100, 800, 24)
    f = v.fleet_ladder(0.5, 6, 1.1)
    L = v.schedule_aware(c, 0.5, 0.5, f)[0]
    b = np.concatenate([[0.0], np.cumsum([s[0] for s in f])])
    interior = (L > 0.5 + 1e-9) & (L < 1.5 - 1e-9) & ~np.any(np.isclose(L[:, None], b[None, :]), axis=1)
    mc = c[interior] * v.marginal_efficiency(L[interior], f)
    assert interior.sum() <= 1 or np.ptp(mc) < 1e-6 * mc.mean()


def test_saving_monotone_in_gap():
    C = _sine_days(30, amp=0.35, seed=9)
    s = [v.evaluate(C, 0.5, 0.2, v.fleet_two_tier(0.2, k))["saving_aware"] for k in (1.0, 1.1, 1.2, 1.4, 2.0)]
    assert all(a >= b - 1e-12 for a, b in zip(s, s[1:]))
    assert s[-1] == pytest.approx(0.0, abs=1e-12) or v.breakeven_k(C).max() > 2.0
