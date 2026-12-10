import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from carbonshift import verification as V


def test_waterfill_days_is_the_daily_lp_optimum():
    rng = np.random.default_rng(1)
    sig = rng.random(24 * 5) * 300
    phi, cap = 0.5, 1.42
    draw = V.waterfill_days(sig, phi, cap)
    for d in range(5):
        s = sig[d * 24:(d + 1) * 24]
        res = linprog(s, A_eq=np.ones((1, 24)), b_eq=[24 * phi],
                      bounds=[(0, cap - (1 - phi))] * 24, method="highs")
        got = draw[d * 24:(d + 1) * 24] - (1 - phi)
        assert got.sum() == pytest.approx(24 * phi)
        assert got.max() <= cap - (1 - phi) + 1e-12
        assert s @ got == pytest.approx(res.fun, rel=1e-9)


def test_mde_and_days_needed_are_inverse():
    n = V.days_needed(5.0, 1.0)
    assert V.mde(5.0, n) == pytest.approx(1.0)
    assert V.days_needed(5.0, 0.0) == np.inf
    assert V.Z_80 == pytest.approx(2.8016, abs=1e-4)


def _toy_grid(days=8, curtail=0.0, margin=None):
    rng = np.random.default_rng(2)
    n = days * 24
    return pd.DataFrame({"average": rng.random(n) * 400, "curtail": np.full(n, curtail),
                         "mef": rng.random(n) * 500 if margin is None else np.full(n, margin)})


def test_shift_is_energy_neutral_so_a_flat_margin_gives_zero_effect():
    g = _toy_grid(margin=450.0)
    assert np.allclose(V.fleet_effect(g, 1000, "average", "mef"), 0.0, atol=1e-6)
    assert np.allclose(V.fleet_effect(g, 1000, "average", "gas"), 0.0, atol=1e-6)


def test_oracle_schedule_beats_average_schedule_on_the_true_margin():
    g = _toy_grid()
    assert V.fleet_effect(g, 500, "oracle").sum() <= V.fleet_effect(g, 500, "average").sum() + 1e-9
    assert V.fleet_effect(g, 500, "oracle").sum() < 0


def test_curtailment_absorbs_load_for_free():
    g = _toy_grid(curtail=1e9, margin=450.0)
    assert np.allclose(V.fleet_effect(g, 1000, "oracle", "gas"), 0.0)


def _ar1(n, rho, sd, rng):
    e = np.empty(n)
    e[0] = rng.normal() * sd
    for t in range(1, n):
        e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * sd * rng.normal()
    return e


def test_paired_design_variance_matches_the_one_minus_rho_law():
    rng = np.random.default_rng(3)
    rho, sd, n = 0.85, 10.0, 200_000
    y = _ar1(n, rho, sd, rng)
    df = pd.DataFrame({"emis": y, "year": 0})
    assert V.paired_sd(df, "none") == pytest.approx(sd * np.sqrt(1 - rho), rel=0.02)
    assert V.residual_sd(df, "none") == pytest.approx(sd, rel=0.05)


def test_switchback_estimates_are_unbiased_and_se_matches_spread():
    rng = np.random.default_rng(4)
    n, reps, tau = 364, 600, -3.0
    est_b, se_b, est_p, se_p = [], [], [], []
    for _ in range(reps):
        y0 = _ar1(n, 0.8, 10.0, rng) + 100
        X = np.ones((n, 1))
        z = (rng.random(n) < 0.5).astype(float)
        e, s = V.switchback_estimate(y0, np.full(n, tau), z, X)
        est_b.append(e), se_b.append(s)
        first = rng.random(n // 2) < 0.5
        z = np.column_stack([first, ~first]).ravel().astype(float)
        e, s = V.switchback_estimate(y0, np.full(n, tau), z, X[:, :0], np.repeat(np.arange(n // 2), 2))
        est_p.append(e), se_p.append(s)
    for est, se in ((est_b, se_b), (est_p, se_p)):
        est, se = np.array(est), np.array(se)
        assert abs(est.mean() - tau) < 4 * est.std() / np.sqrt(reps)
        assert np.mean(se) == pytest.approx(est.std(), rel=0.15)
    assert np.std(est_p) < 0.6 * np.std(est_b)  # pairing exploits persistent noise
