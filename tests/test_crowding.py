import numpy as np

from carbonshift import crowding as cr


def _toy_days(n=6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    bump = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    S = np.array([rng.uniform(200, 1500) * bump for _ in range(n)])
    S[S < 50] = 0.0
    G = np.where(S > 0, 0.0, 5000.0)
    return S, G


def test_free_entry_extremes():
    ebs = np.arange(0, 1001, 100.0)
    gas = 1000.0 - 0.5 * ebs
    assert cr.free_entry(ebs, gas, 0.1)[1] == 1000.0  # cheap storage: build all
    assert cr.free_entry(ebs, gas, 1.0)[1] == 0.0  # dear storage: build none


def test_perfect_substitute_has_zero_long_run_saving():
    ebs = np.arange(0, 5001, 100.0)
    gas_f = 1e4 * np.exp(-ebs / 1500.0)  # convex, decreasing
    gas_s = cr.perfect_substitute_gas(ebs, gas_f, 400.0)
    for n in (0.5, 1.0, 2.0, 4.0):
        r = cr.long_run(ebs, gas_f, gas_s, n)
        if r.k_flat >= 400:
            assert abs(r.long_run) < 1e-6
            assert abs(r.crowded_out - 400.0) < 1e-9
            assert r.short_run > 0


def test_envelope_identity_is_a_lower_bound():
    S, G = _toy_days()
    ebs = np.arange(0, 6001, 250.0)
    gf = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, ebs, shifted=False)
    gs = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, ebs, shifted=True)
    for n in (0.05, 0.2, 0.5, 1.0):
        r = cr.long_run(ebs, gf, gs, n)
        assert r.identity_gap >= -1e-6
        assert r.long_run >= r.short_run - n * r.crowded_out - 1e-6


def test_greedy_matches_lp_without_storage_flat():
    S, G = _toy_days()
    lp = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, [0.0], shifted=False)[0]
    gr = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, [0.0], shifted=False, method="greedy")[0]
    assert abs(lp - gr) < 1e-6 * max(1.0, abs(lp))


def test_storage_and_shifting_are_substitutes_on_toy():
    S, G = _toy_days()
    ebs = np.arange(0, 6001, 250.0)
    gf = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, ebs, shifted=False)
    gs = cr.gas_curve(S, G, 500, 0.5, 1 / 0.7, 0.85, ebs, shifted=True)
    # value of shifting falls as storage grows (F32), so storage's value falls with shifting
    sav = gf - gs
    assert sav[0] > sav[-1]
    assert np.all(np.diff(gf) <= 1e-6) and np.all(np.diff(gs) <= 1e-6)
