import numpy as np

from carbonshift import crowd_in as ci
from carbonshift import mandate as md

PHI, CAP = 0.5, 1 / 0.7


def _toy(n=5, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    bump = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    sol = np.array([rng.uniform(0.6, 1.0) * 1000 * bump for _ in range(n)])
    S = np.where(bump > 0.8, rng.uniform(0, 200, (n, 24)), 0.0)
    G = np.maximum(1500 - 1200 * bump + rng.uniform(-100, 100, (n, 24)), 0.0)
    G[S > 0] = 0.0
    return S, G, sol


def test_target_k_meets_target_minimally():
    S, G, sol = _toy()
    gamma = ci.gas_closed(S, G, 0.8 * sol, 300.0, PHI, CAP, False)
    k = md.target_k(S, G, sol, 300.0, PHI, CAP, gamma, True)
    g = lambda x: ci.gas_closed(S, G, x * sol, 300.0, PHI, CAP, True)  # noqa: E731
    assert g(k) <= gamma + 1e-6
    assert g(k - 1e-4) > gamma  # minimal
    assert k < 0.8  # shifting lets the planner build less


def test_binding_target_long_run_is_zero_and_solar_crowded_out():
    S, G, sol = _toy()
    for km in (0.5, 1.0, 1.5):
        r = md.mandate_long_run(S, G, sol, 300.0, PHI, CAP, km)
        assert r.regime_flat == r.regime_shift == "target"
        assert r.short_run > 0
        assert abs(r.long_run) < 1e-4 * r.short_run
        assert r.crowd_out_mwh > 0
        assert 0 < r.nu_bar <= 1 + 1e-9  # each gas MWh avoided cancels >= 1 MWh of solar


def test_short_run_equals_integral_of_useful_share():
    S, G, sol = _toy()
    r = md.mandate_long_run(S, G, sol, 300.0, PHI, CAP, 1.0)
    integ, nu = md.crowd_out_integral(S, G, sol, 300.0, PHI, CAP, r.k_shift, 1.0, n=201)
    assert abs(integ - r.short_run) < 2e-3 * r.short_run
    assert np.all(nu >= -1e-9) and np.all(nu <= 1 + 1e-9)


def test_target_closed_form_matches_lp():
    S, G, sol = _toy(n=3)
    P, km = 300.0, 0.5
    gs = lambda k: ci.gas_lp(S, G, k * sol, P, PHI, CAP, shifted=True)  # noqa: E731
    gamma = ci.gas_lp(S, G, km * sol, P, PHI, CAP, shifted=False)
    k_lp = md.target_k(S, G, sol, P, PHI, CAP, gamma, True, k_lo=-0.5, k_hi=km, tol=1e-5, gas=gs)
    r = md.mandate_long_run(S, G, sol, P, PHI, CAP, km)
    assert abs(k_lp - r.k_shift) < 1e-4


def test_cheap_solar_is_merchant_regime_with_crowd_in():
    S, G, sol = _toy()
    u_cal = ci.marginal_useful(S, G, sol, 0.0, PHI, CAP, 0.0, False)
    cheap = md.mandate_long_run(S, G, sol, 300.0, PHI, CAP, 0.5, u_star=0.5 * u_cal)
    assert cheap.regime_shift == "merchant"
    assert cheap.k_shift >= cheap.k_flat - 1e-9 and cheap.long_run >= cheap.short_run - 1e-6
    dear = md.mandate_long_run(S, G, sol, 300.0, PHI, CAP, 0.5, u_star=0.95)
    assert dear.regime_flat == dear.regime_shift == "target"
    assert abs(dear.long_run) < 1e-4 * dear.short_run


def test_free_entry_k_may_be_negative():
    S, G, sol = _toy()
    u_cal = ci.marginal_useful(S, G, sol, 0.0, PHI, CAP, 0.0, False)
    k = md.free_entry_k(S, G, sol, 0.0, PHI, CAP, min(0.999, 1.1 * u_cal), False)
    assert k <= 0.0


def test_dividend_formula():
    assert abs(md.dividend_per_tonne(49.0, 1.0, 490.0) - 100.0) < 1e-9
    assert md.dividend_per_tonne(50.0, 0.5) > md.dividend_per_tonne(50.0, 1.0)
