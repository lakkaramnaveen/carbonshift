import numpy as np
import pytest
from scipy.optimize import linprog

from carbonshift import replan as R


def _lp(f, work, rate):
    n = len(f)
    res = linprog(f, A_eq=np.ones((1, n)), b_eq=[work], bounds=[(0, rate)] * n, method="highs")
    return res.fun


def test_fill_matches_lp():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(2, 25))
        f = rng.normal(300, 80, n)
        rate = rng.uniform(0.3, 1.5)
        work = rng.uniform(0, rate * n)
        x = R.fill(f, work, rate)
        assert x.sum() == pytest.approx(work)
        assert x.max() <= rate + 1e-12
        assert f @ x == pytest.approx(_lp(f, work, rate), rel=1e-9, abs=1e-9)


def test_fill_infeasible_raises():
    with pytest.raises(ValueError):
        R.fill(np.zeros(3), 4.0, 1.0)


def test_yield_bound_random():
    """g.x_f - g.x_g <= ||g - f||_inf * ||x_f - x_g||_1 for every pair of forecasts."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        n = int(rng.integers(3, 24))
        f = rng.normal(300, 60, n)
        g = f + rng.normal(0, rng.uniform(0.1, 30), n)
        rate = rng.uniform(0.5, 2.0)
        work = rng.uniform(0.1, rate * n)
        xf, xg = R.fill(f, work, rate), R.fill(g, work, rate)
        gain = g @ xf - g @ xg
        assert gain >= -1e-9
        assert gain <= np.max(np.abs(g - f)) * np.abs(xf - xg).sum() + 1e-9


def _synthetic(days=420, seed=2):
    rng = np.random.default_rng(seed)
    t = np.arange(24 * days)
    ar = np.zeros(len(t))
    e = rng.normal(0, 15, len(t))
    for i in range(1, len(t)):
        ar[i] = 0.95 * ar[i - 1] + e[i]
    return 350 + 80 * np.sin(2 * np.pi * t / 24) + ar


def test_da_policy_executes_plan_and_conserves_work():
    c = _synthetic()
    _, _, _, stack = R.zone_forecasts(c, 366)
    cd = c[24 * 400: 24 * 401]
    for th in (None, 0.0, 10.0):
        r = R.run_day(cd, stack(400), 0.5, 1.42, th)
        assert r["x"].sum() == pytest.approx(12.0)
        assert r["x"].max() <= 0.92 + 1e-12
        if th is None:
            np.testing.assert_allclose(r["x"], r["da"])
        else:
            assert r["bound_slack"] >= 0


def test_infinite_deadband_equals_day_ahead():
    c = _synthetic()
    o = R.evaluate(c, 0.5, 1.42, 366, thetas=(1e9,))
    p = o["policies"][1e9]
    assert p["dev_share"] == 0
    assert p["kept"] == pytest.approx(o["kept_da"])


def test_perfect_foresight_nowcast_recovers_perfect():
    """A 24 h anchored oracle nowcast at hour 1 knows the rest of the day."""
    c = _synthetic()
    o = R.evaluate(c, 0.5, 1.42, 366, thetas=(0.0,), nowcast=24, anchored=True)
    assert o["policies"][0.0]["kept"] > o["kept_da"]
    assert o["policies"][0.0]["kept"] > 0.95


def test_decay_fit_recovers_ar_coefficient():
    rng = np.random.default_rng(3)
    n = 24 * 400
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.9 * r[i - 1] + rng.normal()
    m = np.zeros(n)
    a = R.fit_decay(r, m, n, 5)
    assert a[1] == pytest.approx(0.9, abs=0.02)
    assert a[3] == pytest.approx(0.9 ** 3, abs=0.03)


def test_envelope_orders():
    c = _synthetic(60)
    rows = R.envelope(c, 0.5, 1.42, [0.5, 1.0, 2.0, 4.0], np.random.default_rng(4), reps=3)
    d = np.array([r["delta"] for r in rows])
    g = np.array([r["gain"] for r in rows])
    m = np.array([r["moved"] for r in rows])
    assert np.polyfit(np.log(d), np.log(g), 1)[0] > 1.6
    assert 0.7 < np.polyfit(np.log(d), np.log(m), 1)[0] < 1.3
